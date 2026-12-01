import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.fast
def test_series_price_compares_both_teams_and_respects_margin():
    app = AppTest.from_string(
        "from app.match_workbench import series_price_panel\n"
        "series_price_panel(['Alpha', 'Bravo'], .60, 'fixture')"
    ).run()
    assert not app.exception
    assert not app.dataframe
    app.number_input[0].set_value(1.60)
    app.number_input[1].set_value(2.60)
    app.run()
    rows = app.dataframe[0].value
    assert rows['Роль'].tolist() == ['Фаворит', 'Андердог']
    assert rows['По цене'].tolist() == ['Пропуск', 'Положительный EV']
    app.number_input[0].set_value(2.60).run()
    assert app.dataframe[0].value['Роль'].tolist() == ['Равная линия'] * 2
