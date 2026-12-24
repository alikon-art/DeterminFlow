"""Suite-only loopback guard, inherited by Python subprocesses through PYTHONPATH."""
import ipaddress
import os
import socket

if os.environ.get("CORE_TEST_LOCAL_ONLY") == "1":
    _connect = socket.socket.connect
    _connect_ex = socket.socket.connect_ex
    _getaddrinfo = socket.getaddrinfo

    def _local(host):
        if host in (None, "", "localhost", "localhost.localdomain"):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def _check(address):
        if isinstance(address, tuple) and (
            not _local(address[0]) or str(address[1]) == "5432"
        ):
            raise OSError("test suite allows only loopback and blocks shared PostgreSQL port 5432")

    def connect(self, address):
        _check(address)
        return _connect(self, address)

    def connect_ex(self, address):
        _check(address)
        return _connect_ex(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if not _local(host):
            raise OSError("test suite blocks non-loopback DNS")
        return _getaddrinfo(host, *args, **kwargs)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex
    socket.getaddrinfo = getaddrinfo
