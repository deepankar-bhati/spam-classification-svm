"""Parser robustness and four parser fixes (synthetic e-mails only)."""

from __future__ import annotations

import base64

from conftest import make_email
from spam_svm.data_loader import choose_body, parse_email_bytes
from spam_svm.preprocessing import html_to_text, normalized_body_hash

STUB = "Your e-mail program does not support HTML."     # Yahoo Groups-style plain stub


def _alternative(plain: str, html: str) -> bytes:
    body = (
        "--XYZ\r\nContent-Type: text/plain; charset=us-ascii\r\n\r\n" + plain + "\r\n"
        "--XYZ\r\nContent-Type: text/html; charset=us-ascii\r\n\r\n" + html + "\r\n--XYZ--\r\n"
    )
    return make_email({"Subject": "weekly digest", "MIME-Version": "1.0",
                       "Content-Type": 'multipart/alternative; boundary="XYZ"'}, body)


# --------------------------------------------------------------- fix 1: Yahoo visible-text rule

def test_yahoo_rule_compares_visible_text_not_markup_length():
    # Raw HTML is far more than 2x the stub, but its *visible* text is shorter than 2x the stub:
    # the tag bloat must not make the HTML win.
    bloated = "<table>" + "<tr><td><font face='Arial' size='2' color='#000000'></font></td></tr>" * 40 \
              + "<tr><td>Short note.</td></tr></table>"
    assert len(bloated) > 2 * len(STUB)
    assert len(html_to_text(bloated)) <= 2 * len(STUB)
    assert choose_body([STUB], [bloated]) == STUB


def test_yahoo_rule_switches_to_html_when_visible_text_is_richer():
    html = "<p>" + "The meeting moves to Thursday afternoon in room four. " * 5 + "</p>"
    assert len(html_to_text(html)) > 2 * len(STUB)
    assert choose_body([STUB], [html]).startswith("The meeting moves")
    p = parse_email_bytes(_alternative(STUB, html))
    assert p.body.startswith("The meeting moves") and p.has_html


def test_plain_text_kept_when_comparable_to_html():
    plain = "Lunch at noon tomorrow, see you there."
    html = "<p>Lunch at <b>noon</b> tomorrow, see you there.</p>"
    assert choose_body([plain], [html]) == plain


# --------------------------------------------------------------- fix 2: unclosed <head>/<style>

def test_unclosed_head_and_style_are_recovered():
    html = "<html><head><title>T<style>p { color: red; } .x { font-size: 9px }<body><p>Visible words here</p>"
    text = html_to_text(html)
    assert "Visible words here" in text
    assert "color" not in text and "font-size" not in text


def test_script_content_never_visible():
    assert html_to_text("<body><script>var a = 1;</script><p>Hello</p></body>") == "Hello"


# --------------------------------------------------------------- fix 3: link-only bodies keep the subject

def test_link_only_bodies_include_subject_in_dedup_key():
    body = "http://news.example.org/item?id=4411\n2002-08-21 10:00"
    a = normalized_body_hash("Kernel 2.4.19 released", body)
    b = normalized_body_hash("New GNOME release", body)
    assert a != b, "different news items sharing a link-only template must not collapse"


def test_prose_bodies_ignore_subject_in_dedup_key():
    body = "Please find the agenda for Thursday's planning meeting attached to this message."
    assert normalized_body_hash("Agenda", body) == normalized_body_hash("Re: Agenda (updated)", body)


def test_digit_runs_are_masked_in_dedup_key():
    a = "Order reference 11111 confirms shipment of the requested parts to the warehouse today."
    b = a.replace("11111", "98765")
    assert normalized_body_hash("x", a) == normalized_body_hash("y", b)


# --------------------------------------------------------------- fix 4: image-only HTML dedup

def test_image_only_html_keyed_on_markup():
    m1 = '<html><body><a href="http://img.example.com/c?id=123"><img src="http://img.example.com/1.gif"></a></body></html>'
    m2 = m1.replace("123", "987").replace("1.gif", "2.gif")
    assert normalized_body_hash("Subject one", "", m1) == normalized_body_hash("Totally different", "", m2)
    other = '<html><body><table><tr><td><img src="http://img.example.com/banner.gif"></td></tr></table></body></html>'
    assert normalized_body_hash("s", "", m1) != normalized_body_hash("s", "", other)


def test_no_content_gives_empty_key():
    assert normalized_body_hash("", "", "") == ""


# --------------------------------------------------------------- general MIME robustness

def test_plain_text_email():
    p = parse_email_bytes(make_email({"Subject": "Hello", "From": "a@example.com"}, "Just a short note."))
    assert p.subject == "Hello" and p.body == "Just a short note." and not p.has_html
    assert p.headers["From"] == "a@example.com"


def test_html_only_email_is_rendered_to_visible_text():
    raw = make_email({"Subject": "Offer", "Content-Type": "text/html"},
                     "<html><body><h1>Big</h1><p>Visible <a href='http://x.example.com'>link text</a></p></body></html>")
    p = parse_email_bytes(raw)
    assert p.has_html and "Visible" in p.body and "link text" in p.body and "<p>" not in p.body


def test_unknown_charset_falls_back_without_crashing():
    raw = make_email({"Subject": "cs", "Content-Type": "text/plain; charset=x-nonexistent-42"},
                     "caf\xe9 au lait".encode("latin-1"))
    p = parse_email_bytes(raw)
    assert "caf" in p.body and "au lait" in p.body
    assert any(i.startswith(("unknown_charset", "get_content")) for i in p.issues)


def test_multipart_without_boundary_is_recorded():
    raw = make_email({"Subject": "nb", "Content-Type": "multipart/alternative"}, "Plain words with no boundary.")
    p = parse_email_bytes(raw)
    assert "Plain words" in p.body
    assert "multipart_without_boundary" in p.issues or p.issues


def test_corrupt_multipart_missing_close_boundary():
    body = "--B1\r\nContent-Type: text/plain\r\n\r\nFirst part text.\r\n--B1\r\nContent-Type: text/plain\r\n\r\nSecond"
    raw = make_email({"Subject": "corrupt", "Content-Type": 'multipart/mixed; boundary="B1"'}, body)
    p = parse_email_bytes(raw)
    assert "First part text." in p.body and "Second" in p.body
    assert p.n_parts == 2
    assert any("defect" in i for i in p.issues)


def test_attachments_are_not_body_text():
    body = ("--Q\r\nContent-Type: text/plain\r\n\r\nSee attached.\r\n"
            "--Q\r\nContent-Type: text/plain\r\nContent-Disposition: attachment; filename=a.txt\r\n\r\n"
            "SECRET ATTACHMENT CONTENT\r\n--Q--\r\n")
    p = parse_email_bytes(make_email({"Subject": "att", "Content-Type": 'multipart/mixed; boundary="Q"'}, body))
    assert p.body == "See attached." and "SECRET" not in p.body


def test_empty_body_keeps_subject():
    p = parse_email_bytes(make_email({"Subject": "Only a subject"}, ""))
    assert p.subject == "Only a subject" and p.body == ""


def test_encoded_subject_is_decoded():
    p = parse_email_bytes(make_email({"Subject": "=?utf-8?b?Q2Fmw6kgbWVudQ==?="}, "x"))
    assert p.subject == "Café menu"


def test_malformed_bytes_never_raise():
    for raw in (b"", b"\xff\xfe\x00garbage", b"Subject: \xff\r\n\r\n\xff\xfe", b"no headers at all"):
        p = parse_email_bytes(raw)
        assert isinstance(p.body, str) and isinstance(p.subject, str)


# --------------------------------------------------------------- same parse on every Python version

def test_script_inside_iframe_is_not_visible_text():
    html = ("<body><iframe src='http://x.example.com'><script src='http://x.example.com/a.js'>\n</script></iframe>"
            "<p>Hello</p></body>")
    assert html_to_text(html) == "Hello"


def test_text_after_a_base64_body_is_dropped():
    body = base64.b64encode(b"Meet at noon.").decode() + "\r\n\r\nList footer that is not encoded\r\n"
    p = parse_email_bytes(make_email({"Subject": "b64", "Content-Type": "text/plain; charset=us-ascii",
                                      "Content-Transfer-Encoding": "base64"}, body))
    assert p.body == "Meet at noon."
    assert "text_after_base64" in p.issues
