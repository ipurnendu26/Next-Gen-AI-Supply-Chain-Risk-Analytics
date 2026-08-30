from data_fetching.api_collectors import FinanceCollector, SupplierCollector


def test_supplier_data_is_explicitly_simulated():
    data = SupplierCollector().fetch_supplier_status(["SUPP001"])
    assert data["SUPP001"]["data_mode"] == "simulated"


def test_logistics_data_is_explicitly_simulated():
    data = SupplierCollector().fetch_logistics_data()
    assert data["data_mode"] == "simulated"


def test_finance_data_is_explicitly_simulated():
    data = FinanceCollector().fetch_market_indicators()
    assert data["data_mode"] == "simulated"
