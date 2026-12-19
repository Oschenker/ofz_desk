import logging
import os
import signal
import sys
import time
from pathlib import Path

import django

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "myproject.settings")
django.setup()

from ofz_desk.models import BotConfig
from ofz_desk.services import run_ofz_step
from ofz_desk.api import TkAPI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ofz_daemon")

RECALC_SEC = 600
SHIFT_PCT = 0.15
RUNNING = True


def _stop(*_args):
    global RUNNING
    RUNNING = False


def main():
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    cfg, _ = BotConfig.objects.get_or_create(name="default")
    if not cfg.tbank_token:
        raise RuntimeError("Не задан tbank_token в BotConfig")

    live_quotes = {}
    last_calc_quotes = {}
    figi_map = run_ofz_step(live_quotes)
    last_calc_ts = time.monotonic()
    last_calc_quotes = {k: v.copy() for k, v in live_quotes.items()}

    with TkAPI(cfg.tbank_token, sandbox=True) as api:
        stream = api.stream_orderbooks(list(figi_map.keys()), depth=1)
        for resp in stream:
            if not RUNNING:
                break
            if not resp.HasField("orderbook"):
                continue

            ob = resp.orderbook
            secid = figi_map.get(ob.figi)
            if not secid:
                continue

            q = live_quotes.setdefault(secid, {"bid": 0.0, "offer": 0.0})
            if ob.bids:
                q["bid"] = float(api.quotation_to_decimal(ob.bids.item(0).price))
            if ob.asks:
                q["offer"] = float(api.quotation_to_decimal(ob.asks.item(0).price))

            now = time.monotonic()
            shifted = any(
                abs(q["bid"] - last_calc_quotes.get(secid, {}).get("bid", 0.0)) >= SHIFT_PCT
                or abs(q["offer"] - last_calc_quotes.get(secid, {}).get("offer", 0.0)) >= SHIFT_PCT
                for secid, q in live_quotes.items()
            )
            if now - last_calc_ts >= RECALC_SEC or shifted:
                figi_map = run_ofz_step(live_quotes)
                last_calc_ts = now
                last_calc_quotes = {k: v.copy() for k, v in live_quotes.items()}


if __name__ == "__main__":
    main()
