from decimal import Decimal
from logging import getLogger

import grpc
from django.conf import settings

from ofz_desk.proto.tinkoff import (
    common_pb2,
    instruments_pb2,
    instruments_pb2_grpc,
    marketdata_pb2,
    marketdata_pb2_grpc,
    operations_pb2,
    operations_pb2_grpc,
    orders_pb2,
    orders_pb2_grpc,
    sandbox_pb2,
    sandbox_pb2_grpc,
    users_pb2,
    users_pb2_grpc,
)

logger = getLogger(__name__)

class TkAPI:

    SERVICE_URL = 'invest-public-api.tbank.ru:443'
    SANDBOX_URL = 'sandbox-invest-public-api.tbank.ru:443'
    OPERATION_TYPE = operations_pb2.OperationType
    ORDER_TYPE = orders_pb2.OrderType
    ORDER_DIRECTION = orders_pb2.OrderDirection
    PRICE_TYPE = orders_pb2.PriceType

    def __init__(self, token, sandbox: bool = False):
        self.token = token
        self.sandbox = sandbox
        self.service_url = self.SANDBOX_URL if sandbox else self.SERVICE_URL
        self.metadata = [('authorization', f'Bearer {self.token}')]
        
        try:
            ca_path = getattr(settings, 'CA_PATH', '')
            # Читаем все доверенные сертификаты ОС (включая Минцифры)
            with open(ca_path, 'rb') as f:
                root_certificates = f.read()
            # Инициализируем учетные данные с нашими сертификатами
            self.creds = grpc.ssl_channel_credentials(root_certificates=root_certificates)
        except FileNotFoundError:
            # Запасной вариант, если файл не найден (например, при локальной разработке)
            self.creds = grpc.ssl_channel_credentials()

        self.channel = None # Резервируем место под канал

    def __enter__(self):
        # Создаем канал при входе в with
        self.channel = grpc.secure_channel(self.service_url,self.creds)
        return self # Возвращаем сам объект, чтобы вызывать методы

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Закрываем канал при выходе, даже если была ошибка
        if self.channel:
            self.channel.close()

    @staticmethod
    def quotation_to_decimal(quotation) -> Decimal:
        """Аналог tinkoff.invest.utils.quotation_to_decimal"""
        if not quotation: 
            return Decimal('0')
        return Decimal(quotation.units) + Decimal(quotation.nano) / Decimal('1000000000')

    @staticmethod
    def decimal_to_quotation(value: Decimal) -> common_pb2.Quotation:
        """Аналог tinkoff.invest.utils.decimal_to_quotation"""
        units = int(value)
        nano = int((value - units) * Decimal('1000000000'))
        return common_pb2.Quotation(units=units, nano=nano)

    @staticmethod
    def money_to_decimal(money) -> Decimal:
        """Аналог tinkoff.invest.utils.money_to_decimal (для объектов с валютой)"""
        if not money: 
            return Decimal('0')
        return Decimal(money.units) + Decimal(money.nano) / Decimal('1000000000')

    # --- ЦЕНЫ (Самое частое) ---
    def get_last_price(self, instrument_ids: list):
        """Метод для get_last_price и get_last_price_sandbox"""
        print(self.channel)
        stub = marketdata_pb2_grpc.MarketDataServiceStub(self.channel)
        return stub.GetLastPrices(
            marketdata_pb2.GetLastPricesRequest(instrument_id=instrument_ids),
            metadata=self.metadata,
        )

    # --- АККАУНТЫ И ПОРТФЕЛЬ ---
    def get_accounts(self):
        stub = users_pb2_grpc.UsersServiceStub(self.channel)
        return stub.GetAccounts(users_pb2.GetAccountsRequest(), metadata=self.metadata)

    def get_portfolio(self, account_id):
        stub = operations_pb2_grpc.OperationsServiceStub(self.channel)
        request = operations_pb2.PortfolioRequest(account_id=account_id)
        return stub.GetPortfolio(request, metadata=self.metadata)

    # --- ОПЕРАЦИИ ---
    def get_account_operations(self, account_id, from_date, to_date, state=1):
        
        stub = operations_pb2_grpc.OperationsServiceStub(self.channel)
        request = operations_pb2.OperationsRequest(
            account_id=account_id, 
            from_google=from_date, # тут нужны Timestamp
            to=to_date,
            state=state
        )
        return stub.GetOperations(request, metadata=self.metadata).operations

    def get_operations_by_cursor(self, account_id, from_date=None, to_date=None, cursor="", limit=100, state=1):
        """Получение операций с использованием курсора (пагинация)"""
        stub = operations_pb2_grpc.OperationsServiceStub(self.channel)
        request = operations_pb2.GetOperationsByCursorRequest()
        request.account_id = str(account_id)
        request.cursor = str(cursor)
        request.limit = int(limit)
        request.state = int(state)

        if from_date:
            setattr(request, "from", from_date)
        if to_date:
            request.to = to_date
        
        # Возвращаем объект ответа полностью (в нем будет список операций и следующий курсор)
        return stub.GetOperationsByCursor(request, metadata=self.metadata)

    def create_broker_report(self, account_id, from_date, to_date):
        """Заказ формирования брокерского отчета. Возвращает task_id или словарь {'error': ...}."""
        stub = operations_pb2_grpc.OperationsServiceStub(self.channel)
        gen_req = operations_pb2.GenerateBrokerReportRequest(account_id=str(account_id))
        getattr(gen_req, "from").CopyFrom(from_date)
        gen_req.to.CopyFrom(to_date)

        request = operations_pb2.BrokerReportRequest(
            generate_broker_report_request=gen_req
        )
        try:
            resp = stub.GetBrokerReport(request, metadata=self.metadata)
            return resp.generate_broker_report_response.task_id
        except grpc.RpcError as e:
            return self.handle_rpc_error(e, 'заказа брокерского отчета')

    def get_broker_report(self, task_id, page=0):
        """Получение готового брокерского отчета по task_id (все страницы). Возвращает список строк или {'error': ...}."""
        stub = operations_pb2_grpc.OperationsServiceStub(self.channel)
        try:
            get_req = operations_pb2.GetBrokerReportRequest(
                task_id=str(task_id),
                page=int(page),
            )
            request = operations_pb2.BrokerReportRequest(
                get_broker_report_request=get_req
            )
            resp = stub.GetBrokerReport(request, metadata=self.metadata)
            rep_data = resp.get_broker_report_response

            items = list(rep_data.broker_report)
            for p in range(1, rep_data.pagesCount):
                next_req = operations_pb2.BrokerReportRequest(
                    get_broker_report_request=operations_pb2.GetBrokerReportRequest(
                        task_id=str(task_id),
                        page=p,
                    )
                )
                next_resp = stub.GetBrokerReport(next_req, metadata=self.metadata)
                items.extend(next_resp.get_broker_report_response.broker_report)

            return items
        except grpc.RpcError as e:
            return self.handle_rpc_error(e, 'получения брокерского отчета')

    # --- СПИСКИ ИНСТРУМЕНТОВ ---
    def get_instruments_list(self, instrument_type="shares"):
        """Для get_shares_list, get_bonds_list и т.д."""
        
        stub = instruments_pb2_grpc.InstrumentsServiceStub(self.channel)
        request = instruments_pb2.InstrumentsRequest(instrument_status=1)
        match instrument_type:
            case "shares": return stub.Shares(request, metadata=self.metadata)
            case "bonds": return stub.Bonds(request, metadata=self.metadata)
            case "etfs": return stub.Etfs(request, metadata=self.metadata)
            case "currencies": return stub.Currencies(request, metadata=self.metadata)
            case "futures": return stub.Futures(request, metadata=self.metadata)


    # --- ОРДЕРА ---
    def post_order(self, quantity, direction, account_id, order_type, instrument_id, price=None):
        
            stub = orders_pb2_grpc.OrdersServiceStub(self.channel)
            import uuid
            request = orders_pb2.PostOrderRequest(
                quantity=quantity,
                direction=direction,
                account_id=account_id,
                order_type=order_type,
                instrument_id=instrument_id,
                order_id=str(uuid.uuid4()),
            )
            if price: request.price.CopyFrom(price) # Quotation
            return stub.PostOrder(request, metadata=self.metadata)

    def handle_rpc_error(self, e, action_name):
        """Разбор ошибки gRPC (аналог RequestError из SDK)"""
        # 1. Достаем детали и код статуса
        details = e.details()
        status_code = e.code().name
        
        # 2. Вытягиваем метаданные (tracking-id и сообщение от самого Тинькофф)
        # В gRPC метаданные приходят списком кортежей
        meta = dict(e.initial_metadata() + e.trailing_metadata())
        message = meta.get('message', details)
        
        # 4. Возвращаем словарь, который ждут твои views.py
        return {'error': f'Ошибка {action_name}. Код ошибки: {status_code}. Сообщение: {message}.'}

    # --- ПЕСОЧНИЦА (SANDBOX gRPC) ---
    def get_sandbox_accounts(self):
        stub = sandbox_pb2_grpc.SandboxServiceStub(self.channel)
        return stub.GetSandboxAccounts(
            users_pb2.GetAccountsRequest(),
            metadata=self.metadata,
        )

    def open_sandbox_account(self):
        stub = sandbox_pb2_grpc.SandboxServiceStub(self.channel)
        return stub.OpenSandboxAccount(
            sandbox_pb2.OpenSandboxAccountRequest(),
            metadata=self.metadata,
        )

    def sandbox_pay_in(self, account_id: str, amount_rub: Decimal):
        stub = sandbox_pb2_grpc.SandboxServiceStub(self.channel)
        units = int(amount_rub)
        nano = int((amount_rub - units) * Decimal('1000000000'))
        money = common_pb2.MoneyValue(currency='rub', units=units, nano=nano)
        return stub.SandboxPayIn(
            sandbox_pb2.SandboxPayInRequest(account_id=str(account_id), amount=money),
            metadata=self.metadata,
        )

    def get_sandbox_portfolio(self, account_id: str):
        stub = sandbox_pb2_grpc.SandboxServiceStub(self.channel)
        return stub.GetSandboxPortfolio(
            operations_pb2.PortfolioRequest(account_id=str(account_id)),
            metadata=self.metadata,
        )

    def post_sandbox_order(self, quantity: int, direction: int, account_id: str, order_type: int, instrument_id: str, price=None):
        import uuid
        stub = sandbox_pb2_grpc.SandboxServiceStub(self.channel)
        request = orders_pb2.PostOrderRequest(
            quantity=int(quantity),
            direction=direction,
            account_id=str(account_id),
            order_type=order_type,
            instrument_id=str(instrument_id),
            order_id=str(uuid.uuid4()),
        )
        if price:
            request.price.CopyFrom(price)
        return stub.PostSandboxOrder(request, metadata=self.metadata)

    def stream_orderbooks(self, instrument_ids: list[str], depth: int = 1):
        stub = marketdata_pb2_grpc.MarketDataStreamServiceStub(self.channel)

        def request_iterator():
            instruments = [
                marketdata_pb2.OrderBookInstrument(instrument_id=figi, depth=depth)
                for figi in instrument_ids
            ]
            yield marketdata_pb2.MarketDataRequest(
                subscribe_order_book_request=marketdata_pb2.SubscribeOrderBookRequest(
                    subscription_action=marketdata_pb2.SUBSCRIPTION_ACTION_SUBSCRIBE,
                    instruments=instruments,
                )
            )

        return stub.MarketDataStream(request_iterator(), metadata=self.metadata)
