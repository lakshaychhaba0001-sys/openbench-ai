"""The dashboard answers only under a name of this computer, unless --allow-remote is given (v0.6.1)."""

from __future__ import annotations

import http.client

import pytest

from openbench.serve import create_server, names_this_computer, serve_in_thread


@pytest.fixture(params=[False, True], ids=["local", "allow_remote"])
def server(request, tmp_path):
    made = create_server(tmp_path / "experiments", tmp_path / "reports", port=0, allow_remote=request.param)
    serve_in_thread(made)
    yield made, request.param
    made.shutdown()
    made.server_close()


def _ask(server, hosts, method="GET", path="/"):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
    try:
        connection.putrequest(method, path, skip_host=True)
        for host in hosts:
            connection.putheader("Host", host)
        connection.endheaders()
        reply = connection.getresponse()
        return reply.status, reply.read().decode("utf-8")
    finally:
        connection.close()


@pytest.mark.parametrize("host", ["localhost", "LocalHost:8765", "localhost.", "127.0.0.1:80", "127.0.0.2", "[::1]:8765", "[::1]", "my.localhost:1"])
def test_names_of_this_computer(server, host):
    assert names_this_computer(host)
    assert _ask(server[0], [host])[0] == 200


@pytest.mark.parametrize("host", [
    "example.com", "example.com:8765", "localhost.example.com", "127.0.0.1.example.com", "192.168.1.5:8765", "0.0.0.0", "",
    "localhost@example.com", "localhost:80:80", "[::1", "[::2]", "localhost, example.com", "127.1", "localhost/x",
])
@pytest.mark.parametrize("path", ["/", "/groups", "/reports/a.json", "/nope"])
def test_another_name_gets_an_answer_only_with_allow_remote(server, host, path):
    made, allow_remote = server
    assert not names_this_computer(host)
    status, page = _ask(made, [host], path=path)
    if allow_remote:
        assert status in (200, 404)
    else:
        assert status == 403
        assert f"http://localhost:{made.server_address[1]}/" in page and "--allow-remote" in page
        assert "Runs" not in page and "example.com" not in page


def test_no_header_two_headers_and_head(server):
    made, allow_remote = server
    assert _ask(made, [])[0] == 200  # no browser leaves it out
    assert _ask(made, ["localhost", "example.com"])[0] == (200 if allow_remote else 403)
    assert _ask(made, ["example.com"], "HEAD") == (200 if allow_remote else 403, "")
