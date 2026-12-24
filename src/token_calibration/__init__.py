"""Per-model calibration of the local o200k token count against provider usage.

Samples pair the local count of one request with the input tokens the provider
reported for it. A periodic job turns the recent samples of each model into a
median and a P95 coefficient. Storage uses the shared Core database and
stays off until the process lifespan binds it, so tests and tools never write by accident.
"""
