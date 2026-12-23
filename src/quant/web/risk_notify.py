"""Account-level risk circuit breaker and multi-platform Webhook notifier."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Literal

from pydantic import BaseModel, Field

from quant.web.timeutil import format_hms, today_ymd


def _now_hms() -> str:
    return format_hms()


def _today_ymd() -> str:
    return today_ymd()


WebhookType = Literal["auto", "feishu", "dingtalk", "wecom", "telegram", "generic"]
TripAction = Literal["flatten_and_pause", "tiered", "halt_new_only"]
TripKind = Literal[
    "",
    "daily_loss",
    "total_dd",
    "zero_equity",
    "liquidation",
    "adl",
    "margin_call",
]

# Sentinel embedded in masked secrets echoed back by GET APIs. If a save request
# still contains it, the field is treated as "unchanged" and the stored secret
# is kept instead of being overwritten with the masked placeholder.
SECRET_MASK = "***"


def mask_webhook_url(url: str) -> str:
    """Mask secret-bearing webhook URLs for API responses (tokens/keys never leave server)."""
    clean = (url or "").strip()
    if not clean:
        return ""
    if clean == SECRET_MASK:
        return clean
    # Bare Telegram bot token (e.g. "123456:ABC...")
    if WebhookNotifier._TG_TOKEN_RE.match(clean):
        return f"https://api.telegram.org/bot{SECRET_MASK}/sendMessage"
    try:
        parsed = urllib.parse.urlsplit(clean)
    except ValueError:
        return SECRET_MASK
    host = parsed.hostname or ""
    if not parsed.scheme or not host:
        # Not a parseable URL: assume it is itself a secret
        return SECRET_MASK
    if "api.telegram.org" in host.lower():
        return f"{parsed.scheme}://{host}/bot{SECRET_MASK}/sendMessage"
    return f"{parsed.scheme}://{host}/{SECRET_MASK}"


class RiskConfig(BaseModel):
    enabled: bool = True
    max_daily_loss_pct: float = Field(default=6.0, ge=0.5, le=50.0)
    max_total_dd_pct: float = Field(default=22.0, ge=1.0, le=80.0)
    trip_action: TripAction = "flatten_and_pause"
    auto_pause_on_trip: bool = True
    webhook_url: str = ""
    webhook_type: WebhookType = "auto"
    telegram_chat_id: str = ""
    notify_trades: bool = True
    notify_alerts: bool = True

    def effective_trip_action(self) -> TripAction:
        """Resolve effective trip behavior while preserving legacy auto_pause_on_trip=False."""
        if self.trip_action == "flatten_and_pause" and not self.auto_pause_on_trip:
            return "halt_new_only"
        return self.trip_action


class RiskStatus(BaseModel):
    tripped: bool = False
    trip_kind: TripKind = ""
    trip_reason: str = ""
    tripped_at: str = ""
    daily_start_equity: float = 0.0
    peak_equity: float = 0.0
    daily_loss_pct: float = 0.0
    total_dd_pct: float = 0.0
    config: RiskConfig = Field(default_factory=RiskConfig)
    # Safe-to-expose credential hints (secrets themselves are masked in config)
    webhook_url_configured: bool = False


class AccountRiskGuard:
    """Evaluates account equity against daily loss and peak-to-trough drawdown limits."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self._lock = threading.Lock()
        if config is None:
            env_url = os.getenv("QUANT_WEBHOOK_URL", "").strip()
            env_chat = os.getenv("QUANT_TELEGRAM_CHAT_ID", "").strip()
            config = RiskConfig(webhook_url=env_url, telegram_chat_id=env_chat)
        self._config = config
        self._tripped: bool = False
        self._trip_kind: TripKind = ""
        self._trip_reason: str = ""
        self._tripped_at: str = ""
        self._daily_date: str = ""
        self._daily_start_equity: float = 0.0
        self._peak_equity: float = 0.0
        self._last_daily_loss_pct: float = 0.0
        self._last_total_dd_pct: float = 0.0

    @property
    def config(self) -> RiskConfig:
        with self._lock:
            return self._config.model_copy()

    def status(self) -> RiskStatus:
        with self._lock:
            return self._build_status_locked()

    def _build_status_locked(self) -> RiskStatus:
        safe_cfg = self._config.model_copy()
        safe_cfg.webhook_url = mask_webhook_url(safe_cfg.webhook_url)
        return RiskStatus(
            tripped=self._tripped,
            trip_kind=self._trip_kind,
            trip_reason=self._trip_reason,
            tripped_at=self._tripped_at,
            daily_start_equity=round(self._daily_start_equity, 2),
            peak_equity=round(self._peak_equity, 2),
            daily_loss_pct=round(self._last_daily_loss_pct, 2),
            total_dd_pct=round(self._last_total_dd_pct, 2),
            config=safe_cfg,
            webhook_url_configured=bool(self._config.webhook_url.strip()),
        )

    def evaluate(
        self, current_equity: float, today_str: str | None = None
    ) -> tuple[RiskStatus, bool]:
        """Update equity high-watermarks and check daily loss / total DD circuit breakers."""
        eq = float(current_equity)
        day = today_str or _today_ymd()
        newly_tripped = False
        with self._lock:
            if not math.isfinite(eq):
                return self._build_status_locked(), False
            if eq <= 0.0:
                # Ignore 0.0 before any positive equity baseline has been established
                # (e.g., fresh connect where CCXT filtered uninitialized assets).
                if eq == 0.0 and self._peak_equity <= 0.0 and self._daily_start_equity <= 0.0:
                    return self._build_status_locked(), False
                # 穿仓/净值归零是最极端的触发条件，必须熔断而非跳过
                if self._config.enabled and (not self._tripped or self._trip_kind != "zero_equity"):
                    self._tripped = True
                    self._trip_kind = "zero_equity"
                    self._tripped_at = _now_hms()
                    self._trip_reason = "账户净值已归零或穿仓（equity <= 0），熔断触发"
                    if self._daily_start_equity > 0.0:
                        self._last_daily_loss_pct = 100.0
                    if self._peak_equity > 0.0:
                        self._last_total_dd_pct = 100.0
                    newly_tripped = True
                return self._build_status_locked(), newly_tripped

            if self._daily_date != day or self._daily_start_equity <= 0.0:
                self._daily_date = day
                self._daily_start_equity = eq

            if self._peak_equity <= 0.0 or eq > self._peak_equity:
                self._peak_equity = eq

            daily_loss_pct = (
                max(0.0, ((self._daily_start_equity - eq) / self._daily_start_equity) * 100.0)
                if self._daily_start_equity > 0.0
                else 0.0
            )
            total_dd_pct = (
                max(0.0, ((self._peak_equity - eq) / self._peak_equity) * 100.0)
                if self._peak_equity > 0.0
                else 0.0
            )
            self._last_daily_loss_pct = daily_loss_pct
            self._last_total_dd_pct = total_dd_pct

            if self._config.enabled:
                if total_dd_pct >= self._config.max_total_dd_pct:
                    # Escalate from any other latch (daily_loss, margin call, ADL…):
                    # an external liquidation latch must never mask a drawdown breach.
                    if not self._tripped or self._trip_kind != "total_dd":
                        self._tripped = True
                        self._trip_kind = "total_dd"
                        self._tripped_at = _now_hms()
                        self._trip_reason = (
                            f"账户总回撤达到 -{total_dd_pct:.2f}% "
                            f"(阈值 -{self._config.max_total_dd_pct:.1f}%)"
                        )
                        newly_tripped = True
                elif daily_loss_pct >= self._config.max_daily_loss_pct and not self._tripped:
                    self._tripped = True
                    self._trip_kind = "daily_loss"
                    self._tripped_at = _now_hms()
                    self._trip_reason = (
                        f"单日亏损达到 -{daily_loss_pct:.2f}% "
                        f"(阈值 -{self._config.max_daily_loss_pct:.1f}%)"
                    )
                    newly_tripped = True

            return self._build_status_locked(), newly_tripped

    def update_config(self, cfg: RiskConfig) -> RiskStatus:
        with self._lock:
            new_cfg = cfg.model_copy()
            # 前端会原样回传 GET 接口里的掩码占位；此时保留真实凭证
            clean_new = new_cfg.webhook_url.strip()
            current_masked = mask_webhook_url(self._config.webhook_url)
            if clean_new == SECRET_MASK or (
                self._config.webhook_url.strip() and clean_new == current_masked
            ):
                new_cfg.webhook_url = self._config.webhook_url
            self._config = new_cfg
            if not self._config.enabled and self._tripped:
                self._tripped = False
                self._trip_kind = ""
                self._trip_reason = ""
                self._tripped_at = ""
            return self._build_status_locked()

    def reset_breaker(self, current_equity: float = 0.0) -> RiskStatus:
        with self._lock:
            self._tripped = False
            self._trip_kind = ""
            self._trip_reason = ""
            self._tripped_at = ""
            self._daily_date = _today_ymd()
            if current_equity > 0.0:
                self._daily_start_equity = float(current_equity)
                self._peak_equity = float(current_equity)
            else:
                self._daily_start_equity = 0.0
                self._peak_equity = 0.0
            self._last_daily_loss_pct = 0.0
            self._last_total_dd_pct = 0.0
            return self._build_status_locked()

    def trip_external(self, reason: str, kind: str = "liquidation") -> tuple[RiskStatus, bool]:
        """Force-trip circuit breaker on external exchange liquidation / ADL / margin-call."""
        with self._lock:
            norm_kind = str(kind or "liquidation")
            newly_tripped = (not self._tripped) or (self._trip_kind != norm_kind)
            self._tripped = True
            self._trip_kind = norm_kind
            self._tripped_at = _now_hms()
            self._trip_reason = str(reason)
            return self._build_status_locked(), newly_tripped

    def sync_baseline(self, current_equity: float) -> RiskStatus:
        """Recalibrate daily-start and peak equity after manual deposits/withdrawals."""
        with self._lock:
            eq = float(current_equity)
            if math.isfinite(eq) and eq > 0.0:
                self._daily_date = _today_ymd()
                self._daily_start_equity = eq
                self._peak_equity = eq
                self._last_daily_loss_pct = 0.0
                self._last_total_dd_pct = 0.0
            return self._build_status_locked()

    def export_state(self) -> dict[str, object]:
        with self._lock:
            return {
                "config": self._config.model_dump(),
                "tripped": self._tripped,
                "trip_kind": self._trip_kind,
                "trip_reason": self._trip_reason,
                "tripped_at": self._tripped_at,
                "daily_date": self._daily_date,
                "daily_start_equity": self._daily_start_equity,
                "peak_equity": self._peak_equity,
            }

    def import_state(self, payload: dict[str, object]) -> None:
        with self._lock:
            raw_cfg = payload.get("config")
            if isinstance(raw_cfg, dict):
                try:
                    self._config = RiskConfig(**raw_cfg)
                except Exception:  # noqa: BLE001
                    pass
            self._tripped = bool(payload.get("tripped", False))
            raw_kind = str(payload.get("trip_kind") or "")
            self._trip_kind = (
                raw_kind if raw_kind in ("daily_loss", "total_dd", "zero_equity") else ""
            )  # type: ignore[assignment]
            self._trip_reason = str(payload.get("trip_reason") or "")
            self._tripped_at = str(payload.get("tripped_at") or "")
            self._daily_date = str(payload.get("daily_date") or "")
            self._daily_start_equity = float(payload.get("daily_start_equity") or 0.0)
            self._peak_equity = float(payload.get("peak_equity") or 0.0)


class WebhookNotifier:
    """Multi-platform non-blocking Webhook notifier (Feishu / DingTalk / WeCom / Telegram)."""

    _TG_TOKEN_RE = re.compile(r"^\d{5,}:[A-Za-z0-9_-]{20,}$")

    def __init__(self, proxy: str | None = None) -> None:
        self._proxy = proxy.strip() if proxy and proxy.strip() else None
        self._lock = threading.Lock()
        self.muted = False
        self._last_sent: dict[str, float] = {}
        self._sending: set[str] = set()
        self._last_error: str = ""

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def _record_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message

    def clear_error(self) -> None:
        with self._lock:
            self._last_error = ""

    def set_proxy(self, proxy: str | None) -> None:
        with self._lock:
            self._proxy = proxy.strip() if proxy and proxy.strip() else None

    @classmethod
    def detect_webhook_type(cls, url: str) -> str:
        clean = url.strip()
        low = clean.lower()
        if "feishu.cn" in low or "larksuite.com" in low:
            return "feishu"
        if "dingtalk.com" in low:
            return "dingtalk"
        if "qyapi.weixin.qq.com" in low:
            return "wecom"
        if "api.telegram.org" in low or cls._TG_TOKEN_RE.match(clean):
            return "telegram"
        return "generic"

    @classmethod
    def normalize_url(cls, url: str, webhook_type: str = "auto") -> tuple[str, str]:
        """Normalize user-entered Webhook URLs (e.g. bare Telegram token or /getUpdates)."""
        clean = url.strip()
        kind = cls.detect_webhook_type(clean) if webhook_type == "auto" else webhook_type
        if not clean:
            return "", kind

        is_tg = (
            kind == "telegram"
            or "api.telegram.org" in clean.lower()
            or bool(cls._TG_TOKEN_RE.match(clean))
        )
        if is_tg:
            if cls._TG_TOKEN_RE.match(clean):
                return f"https://api.telegram.org/bot{clean}/sendMessage", "telegram"
            if clean.startswith(("http://", "https://")):
                parsed = urllib.parse.urlsplit(clean)
                m = re.match(r"^(/bot[^/]+)(?:/(.*))?$", parsed.path)
                if m:
                    bot_prefix = m.group(1)
                    method = (m.group(2) or "").strip("/")
                    if method.lower() != "sendmessage":
                        rebuilt = urllib.parse.urlunsplit(
                            (
                                parsed.scheme,
                                parsed.netloc,
                                f"{bot_prefix}/sendMessage",
                                parsed.query,
                                parsed.fragment,
                            )
                        )
                        return rebuilt, "telegram"
            return clean, "telegram"
        return clean, kind

    @classmethod
    def build_payload(
        cls,
        title: str,
        message: str,
        level: str,
        webhook_url: str,
        webhook_type: str = "auto",
        chat_id: str = "",
    ) -> dict[str, object]:
        kind = cls.detect_webhook_type(webhook_url) if webhook_type == "auto" else webhook_type
        text = f"[{level}] {title}\n{message}"
        if kind == "feishu":
            return {"msg_type": "text", "content": {"text": text}}
        if kind in ("dingtalk", "wecom"):
            return {"msgtype": "text", "text": {"content": text}}
        if kind == "telegram":
            payload: dict[str, object] = {"text": text}
            if chat_id.strip():
                payload["chat_id"] = chat_id.strip()
            return payload
        return {"title": title, "message": message, "level": level}

    def send_sync(
        self,
        url: str,
        payload: dict[str, object],
        kind: str = "generic",
        timeout: float = 5.0,
    ) -> tuple[bool, str]:
        if self.muted:
            return False, "仅采集模式已禁止通知"
        clean_url = url.strip()
        if not clean_url:
            return False, "未配置 Webhook URL"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            clean_url,
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with self._lock:
                proxy = self._proxy
            if proxy:
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({"http": proxy, "https": proxy})
                )
            else:
                opener = urllib.request.build_opener()
            with opener.open(req, timeout=timeout) as resp:
                code = int(getattr(resp, "status", 200) or 200)
                if not (200 <= code < 300):
                    return False, f"HTTP {code}"
                raw_body = ""
                if hasattr(resp, "read"):
                    raw_body = resp.read(4096).decode("utf-8", errors="replace").strip()

                low_head = raw_body[:200].lower()
                if "<!doctype" in low_head or "<html" in low_head:
                    return (
                        False,
                        "目标地址返回了网页而非 Webhook API，请检查 URL"
                        "（Telegram 请填 Bot Token 或 "
                        "https://api.telegram.org/bot<TOKEN>/sendMessage）",
                    )

                if raw_body.startswith("{"):
                    try:
                        parsed = json.loads(raw_body)
                    except ValueError:
                        parsed = None
                    if isinstance(parsed, dict):
                        if kind == "telegram":
                            if parsed.get("ok") is not True:
                                desc = parsed.get("description") or raw_body[:160]
                                return False, f"Telegram 报错: {desc}"
                            res_obj = parsed.get("result")
                            if not isinstance(res_obj, dict) or "message_id" not in res_obj:
                                return (
                                    False,
                                    "Telegram 接口返回成功但未发出消息"
                                    "（请检查 URL 是否为 /sendMessage）",
                                )
                            return True, f"HTTP {code} · message_id={res_obj['message_id']}"
                        if kind in ("dingtalk", "wecom") and int(parsed.get("errcode") or 0) != 0:
                            return False, f"接口报错({parsed['errcode']}): {parsed.get('errmsg')}"
                        if (
                            kind == "feishu"
                            and int(parsed.get("code") or parsed.get("StatusCode") or 0) != 0
                        ):
                            err_m = parsed.get("msg") or parsed.get("StatusMessage")
                            return False, f"飞书报错: {err_m}"

                return True, f"HTTP {code}"
        except urllib.error.HTTPError as exc:
            err_desc = ""
            try:
                err_raw = exc.read(1024).decode("utf-8", errors="replace").strip()
                err_json = json.loads(err_raw) if err_raw.startswith("{") else None
                if isinstance(err_json, dict):
                    err_desc = str(
                        err_json.get("description")
                        or err_json.get("errmsg")
                        or err_json.get("msg")
                        or err_json.get("detail")
                        or ""
                    )
            except Exception:  # noqa: BLE001
                err_desc = ""
            hint = ""
            if kind == "telegram" and "chat not found" in err_desc.lower():
                hint = "（请确认已先在 Telegram 给机器人发送 /start 且 Chat ID 正确）"
            msg = f"HTTP {exc.code} · {err_desc}{hint}" if err_desc else f"HTTP {exc.code}"
            return False, msg
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

    def notify_async(
        self,
        config: RiskConfig,
        event_key: str,
        title: str,
        message: str,
        level: str = "INFO",
        min_interval_sec: float = 5.0,
    ) -> bool:
        if self.muted:
            return False
        norm_url, kind = self.normalize_url(config.webhook_url, config.webhook_type)
        if not norm_url:
            return False
        if (
            kind == "telegram"
            and not config.telegram_chat_id.strip()
            and "chat_id=" not in norm_url
        ):
            # 静默丢弃会让用户以为通知已配置成功，记录可见错误
            self._record_error(
                "Telegram 通知被跳过：缺少 Chat ID（请先给机器人发 /start 并填写 Chat ID）"
            )
            return False
        now = time.monotonic()
        with self._lock:
            last = self._last_sent.get(event_key, 0.0)
            if (now - last) < min_interval_sec or event_key in self._sending:
                return False
            self._sending.add(event_key)

        payload = self.build_payload(
            title=title,
            message=message,
            level=level,
            webhook_url=norm_url,
            webhook_type=kind,
            chat_id=config.telegram_chat_id,
        )

        def _deliver() -> None:
            ok = False
            detail = ""
            try:
                ok, detail = self.send_sync(norm_url, payload, kind)
            except Exception as exc:  # noqa: BLE001
                ok, detail = False, str(exc)
            finally:
                with self._lock:
                    self._sending.discard(event_key)
                    if ok:
                        # 仅在发送成功后记录节流时间，失败时不占用节流窗口
                        now_mono = time.monotonic()
                        self._last_sent[event_key] = now_mono
                        if len(self._last_sent) > 256:
                            cutoff = now_mono - 3600.0
                            stale = [k for k, ts in self._last_sent.items() if ts < cutoff]
                            for k in stale:
                                self._last_sent.pop(k, None)
                            if len(self._last_sent) > 256:
                                for k in sorted(self._last_sent, key=self._last_sent.__getitem__)[
                                    : len(self._last_sent) - 256
                                ]:
                                    self._last_sent.pop(k, None)
                        self._last_error = ""
                    else:
                        self._last_error = f"Webhook 推送失败({kind}): {detail}"

        threading.Thread(
            target=_deliver,
            name="quant-webhook",
            daemon=True,
        ).start()
        return True
