"""Requested ATM comparison set; no model imports or execution."""
SELECTED_12 = ('seasonal_naive_364', 'ets_ana_weekly', 'sarima_auto_weekly',
               'ridge', 'lasso', 'linear', 'nlinear', 'dlinear', 'olinear',
               'lstm', 'timemixer', 'xgboost')
REUSED_3 = ('seasonal_naive_364', 'dlinear', 'olinear')
NEW_9 = tuple(m for m in SELECTED_12 if m not in REUSED_3)
