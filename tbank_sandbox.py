import uuid
import aiohttp

SANDBOX_REST_BASE = "https://tbank.ru"


class TBankSandboxClient:
    def __init__(self, token: str):
        self.token = token
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _post(self, session: aiohttp.ClientSession, service: str, method: str, payload: dict) -> dict:
        url = f"{SANDBOX_REST_BASE}/tinkoff.public.invest.api.contract.v1.{service}/{method}"
        async with session.post(url, headers=self.headers, json=payload, timeout=15) as resp:
            data = await resp.json()
            if resp.status != 200:
                raise RuntimeError(f"T-Invest Sandbox Error ({resp.status}): {data}")
            return data

    async def ensure_account(self, session: aiohttp.ClientSession, existing_id: str, initial_rub: float) -> str:
        res = await self._post(session, "SandboxService", "GetSandboxAccounts", {})
        accounts = res.get("accounts", [])
        if existing_id and any(a["id"] == existing_id for a in accounts):
            return existing_id
        if accounts:
            return accounts[0]["id"]

        opened = await self._post(session, "SandboxService", "OpenSandboxAccount", {})
        acc_id = opened["accountId"]

        units = int(initial_rub)
        nano = int(round((initial_rub - units) * 1e9))
        await self._post(
            session,
            "SandboxService",
            "SandboxPayIn",
            {
                "accountId": acc_id,
                "amount": {"currency": "rub", "units": str(units), "nano": nano},
            },
        )
        return acc_id

    async def map_secids_to_figi(self, session: aiohttp.ClientSession, secids: list[str]) -> dict[str, str]:
        res = await self._post(
            session,
            "InstrumentsService",
            "Bonds",
            {"instrumentStatus": "INSTRUMENT_STATUS_BASE"},
        )
        wanted = set(secids)
        mapping = {}
        for item in res.get("instruments", []):
            ticker = item.get("ticker", "")
            if ticker in wanted and item.get("classCode") == "TQOB":
                mapping[ticker] = item["figi"]
        return mapping

    async def place_market_order(self, session: aiohttp.ClientSession, account_id: str, figi: str, lots: int, is_buy: bool) -> dict:
        direction = "ORDER_DIRECTION_BUY" if is_buy else "ORDER_DIRECTION_SELL"
        return await self._post(
            session,
            "SandboxService",
            "PostSandboxOrder",
            {
                "figi": figi,
                "quantity": str(lots),
                "direction": direction,
                "accountId": account_id,
                "orderType": "ORDER_TYPE_MARKET",
                "orderId": str(uuid.uuid4()),
            },
        )
