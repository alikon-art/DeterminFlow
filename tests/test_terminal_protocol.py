from src.terminal.protocol import Control, OutputParser, OutputRing, snapshot


def test_recorded_osc_and_other_controls_survive_read_boundaries():
    parser = OutputParser()
    # A prompt transition with CWD (ST), shell markers (BEL), and a title.
    recorded_reads = [
        b"first\r\n\x1b",
        b"]7;file://localhost/tmp/two%20words\x1b",
        b"\\\x1b]633;DF;ready\x07\x1b]133;A\x07\x1b[3",
        b"2m$ \x1b]133;",
        b"B\x07\x1b]2;vim\x1b",
        b"\\\x1b]133;C\x07\x1b[?1049hhi\x1b[?1049l",
        b"\x1b]133;D;1\x1b",
        b"\\next",
    ]
    tokens = [token for chunk in recorded_reads for token in parser.feed(chunk)]
    assert [mark for _, _, mark in tokens if mark] == [
        Control("cwd", "/tmp/two words"), Control("ready"), Control("A"), Control("B"),
        Control("title", "vim"), Control("C"), Control("D", "1"),
    ]
    output = b"".join(data for _, data, mark in tokens if mark is None or mark.kind == "title")
    assert output == b"first\r\n\x1b[32m$ \x1b]2;vim\x1b\\\x1b[?1049hhi\x1b[?1049lnext"

    # Large unknown sequences must not retain an unbounded parser prefix or
    # prevent the following shell marker from being recognized.
    opening = b"\x1b]52;" + b"x" * 8000
    assert b"".join(data for _, data, _ in parser.feed(opening)) == opening
    closing = list(parser.feed(b"\nmore\x07\x1b]133;B\x07"))
    assert closing[-1][2] == Control("B")


def test_snapshot_aligns_only_a_truncated_window():
    ring = OutputRing(20, b"")
    ring.append(b"first\nsecond")
    assert snapshot(ring) == b"first\nsecond"
    ring.append(b"\x1b]0;x\n\x07", plain=False)
    ring.append(b"rest\ncomplete\n")
    assert ring.start > 0
    assert snapshot(ring) == b"complete\n"

    ring = OutputRing(4, b"")
    ring.append("🍏ok".encode())
    assert snapshot(ring) == b"ok"
