import html
import re

from lightrag.utils import logger

_MD_HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s*")
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
# Inline tags the OCR emits on purpose (table cell line breaks, highlights, footnotes).
_KEPT_INLINE_TAG_RE = re.compile(r"&lt;(/?(?:br|mark|sup|sub|b|i|u))\s*/?&gt;", re.IGNORECASE)

_TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
_ESCAPED_TABLE_TAG_RE = re.compile(
    r"&lt;(/?(?:table|thead|tbody|tfoot|tr|td|th))\b(.*?)&gt;", re.IGNORECASE
)
# Page-batch markers written by the OCR step, and wrappers it puts around
# footnotes and seals; only the text inside the wrappers matters.
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_WRAPPER_TAG_RE = re.compile(r"</?(?:small|span|details|summary)\b[^>]*>", re.IGNORECASE)
_CELL_SPAN_RE = re.compile(r"\b(?:row|col)span=[\"']?\d+[\"']?", re.IGNORECASE)


def _inline_markdown_to_html(text):
    """Escape OCR text (a stray "<" would swallow the following markup), keep its
    simple inline tags, drop heading markers and turn **bold** into <b>."""
    text = _KEPT_INLINE_TAG_RE.sub(r"<\1>", html.escape(text, quote=False))
    return _MD_BOLD_RE.sub(r"<b>\1</b>", _MD_HEADING_PREFIX_RE.sub("", text))


class Node:
    def to_html(self):
        raise NotImplementedError


class HeaderNode(Node):
    def __init__(self):
        self.co_quan = []
        self.so_hieu = ""
        self.quoc_hieu = [
            "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM",
            "Độc lập - Tự do - Hạnh phúc",
        ]
        self.ngay_thang = ""
        self.trich_yeu = ""

    def to_html(self):
        left_content = "<br>".join(_inline_markdown_to_html(line) for line in self.co_quan)
        if self.so_hieu:
            left_content += f"<br>-------<br>{_inline_markdown_to_html(self.so_hieu)}"
        if self.trich_yeu:
            left_content += f"<br><i>{_inline_markdown_to_html(self.trich_yeu)}</i>"

        right_content = (
            f"<b>{self.quoc_hieu[0]}<br>{self.quoc_hieu[1]}<br>------------------</b>"
        )
        if self.ngay_thang:
            right_content += f"<br><br><i>{_inline_markdown_to_html(self.ngay_thang)}</i>"

        return f"""
        <table border="0" cellspacing="0" cellpadding="0" width="100%" style="margin-bottom: 20px;">
            <tr>
                <td width="40%" valign="top" align="center" style="font-size: 13pt;"><b>{left_content}</b></td>
                <td width="60%" valign="top" align="center" style="font-size: 13pt;">{right_content}</td>
            </tr>
        </table>
        """


# The legal HTML chunker (legal_document.chunking._extract_html_blocks) only reads
# <p>, <table> and <h1>-<h6> blocks, so text blocks must be <p>, not <div>.
class TitleNode(Node):
    def __init__(self, title):
        self.title = title

    def to_html(self):
        return f'<p style="text-align: center; font-weight: bold; font-size: 14pt; text-transform: uppercase; margin: 20px 0;">{_inline_markdown_to_html(self.title)}</p>'


class RecipientNode(Node):
    def __init__(self):
        self.lines = []

    def to_html(self):
        content = "<br>".join(_inline_markdown_to_html(line) for line in self.lines)
        return f"""
        <table border="0" cellspacing="0" cellpadding="0" width="100%" style="margin-bottom: 15px;">
            <tr>
                <td width="15%" valign="top" align="right"><b>Kính gửi: &nbsp;</b></td>
                <td width="85%" valign="top">{content}</td>
            </tr>
        </table>
        """


class BodyBlockNode(Node):
    def __init__(self, text):
        self.text = text

    def to_html(self):
        text = _inline_markdown_to_html(self.text)
        # Handle list items vs normal paragraphs
        if self.text.startswith("-") or re.match(
            r"^([a-đz])\)", self.text, re.IGNORECASE
        ):
            return f'<p style="text-align: justify; margin-left: 1.27cm; margin-bottom: 6pt;">{text}</p>'
        return f'<p style="text-align: justify; text-indent: 1.27cm; margin-bottom: 6pt;">{text}</p>'


class TableNode(Node):
    """A table the OCR returned as HTML: its structure is kept, the cell text is escaped."""

    def __init__(self, text):
        self.text = text

    def to_html(self):
        return _ESCAPED_TABLE_TAG_RE.sub(
            lambda tag: f"<{' '.join([tag[1], *_CELL_SPAN_RE.findall(tag[2])])}>",
            _inline_markdown_to_html(self.text),
        )


class SignatureNode(Node):
    def __init__(self):
        self.noi_nhan = []
        self.chuc_danh = ""
        self.nguoi_ky = ""

    def to_html(self):
        noi_nhan_html = "<br>".join(_inline_markdown_to_html(line) for line in self.noi_nhan)
        return f"""
        <table border="0" cellspacing="0" cellpadding="0" width="100%" style="margin-top: 30px;">
            <tr>
                <td width="50%" valign="top">
                    <b><i>Nơi nhận:</i></b><br>
                    <span style="font-size: 11pt;">{noi_nhan_html}</span>
                </td>
                <td width="50%" valign="top" align="center">
                    <b>{_inline_markdown_to_html(self.chuc_danh)}</b><br><br><br><br><br>
                    <b>{_inline_markdown_to_html(self.nguoi_ky)}</b>
                </td>
            </tr>
        </table>
        """


class DocumentBuilder:
    def __init__(self):
        self.nodes = []
        self.state = "HEADER"
        self.current_header = HeaderNode()
        self.current_recipient = None
        self.current_signature = None

    def parse(self, md_text):
        md_text = _TABLE_RE.sub(lambda table: "\n" + " ".join(table[0].split()) + "\n", md_text)
        lines = [line.strip() for line in md_text.split("\n") if line.strip()]

        for line in lines:
            lower_line = line.lower()
            # OCR output wraps lines in markdown markers ("##### **Số: ...**"); match on the bare text.
            key = lower_line.strip("#*_> ")

            if _TABLE_RE.fullmatch(line):
                self._close_open_blocks()
                self._commit_header()
                self.state = "BODY"
                self.nodes.append(TableNode(line))
                continue

            # State Transitions
            if line.startswith("---") or (
                self.state == "HEADER" and ("cộng hòa" in key or "độc lập" in key)
            ):
                continue

            if key.startswith("kính gửi:"):
                self._close_open_blocks()
                self._commit_header()
                self.state = "RECIPIENT"
                self.current_recipient = RecipientNode()
                rest = line[line.find(":") + 1 :].strip(" *_")
                if rest:
                    self.current_recipient.lines.append(rest)
                continue

            if key.startswith("nơi nhận:"):
                self._close_open_blocks()
                self._commit_header()
                self.state = "SIGNATURE"
                self.current_signature = SignatureNode()
                rest = line[line.find(":") + 1 :].strip(" *_")
                if rest:
                    self.current_signature.noi_nhan.append(rest)
                continue

            # State Handlers
            if self.state == "HEADER":
                header = self.current_header
                if (
                    not header.ngay_thang
                    and "ngày" in key
                    and "tháng" in key
                    and "năm" in key
                ):
                    header.ngay_thang = line
                elif not header.so_hieu and key.startswith("số:"):
                    header.so_hieu = line
                elif not header.trich_yeu and key.startswith("v/v"):
                    header.trich_yeu = line
                elif key == "quyết định" or key.startswith("chỉ thị"):
                    self._commit_header()
                    self.nodes.append(TitleNode(line))
                    self.state = "BODY"
                elif len(header.co_quan) < 2 and not header.so_hieu:
                    header.co_quan.append(line)
                else:
                    # The header is full: every further line is body content.
                    self._commit_header()
                    self.state = "BODY"
                    self.nodes.append(BodyBlockNode(line))

            elif self.state == "RECIPIENT":
                if (
                    line[0].isupper()
                    and not line.startswith("-")
                    and not key.startswith("đồng kính gửi")
                ):
                    # Kính gửi block ends, body starts
                    self._close_open_blocks()
                    self.state = "BODY"
                    self.nodes.append(BodyBlockNode(line))
                else:
                    self.current_recipient.lines.append(line)

            elif self.state == "BODY":
                self.nodes.append(BodyBlockNode(line))

            elif self.state == "SIGNATURE":
                signature = self.current_signature
                if signature.nguoi_ky:
                    # The signature block is complete; what follows (appendices,
                    # the next part of a consolidated text) is body content.
                    self._close_open_blocks()
                    self.state = "BODY"
                    self.nodes.append(BodyBlockNode(line))
                elif line.isupper() and len(line) > 5 and not line.startswith("-"):
                    signature.chuc_danh = (
                        f"{signature.chuc_danh}<br>{line}" if signature.chuc_danh else line
                    )
                elif signature.chuc_danh:
                    signature.nguoi_ky = line
                else:
                    signature.noi_nhan.append(line)

        # Final commit
        if self.current_header not in self.nodes and self.state == "HEADER":
            self._commit_header()
        self._close_open_blocks()

    def _close_open_blocks(self):
        """Append the open recipient/signature block so it keeps its place in the document."""
        if self.current_recipient is not None:
            self.nodes.append(self.current_recipient)
            self.current_recipient = None
        if self.current_signature is not None:
            self.nodes.append(self.current_signature)
            self.current_signature = None

    def _commit_header(self):
        if self.current_header and self.current_header not in self.nodes:
            self.nodes.append(self.current_header)

    def render(self):
        # Assemble all nodes dynamically
        inner_html = "".join([node.to_html() for node in self.nodes])
        return f"""<!doctype html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <title>Legal Document</title>
</head>
<body>
    <div style="font-family: 'Times New Roman', Times, serif; font-size: 14pt; line-height: 1.5; padding: 40px; background: white;">
        {inner_html}
    </div>
</body>
</html>
"""


def convert_document(md_text):
    # OCR output can carry lone UTF-16 surrogates, which cannot be written as UTF-8.
    md_text = md_text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    md_text = _WRAPPER_TAG_RE.sub("", _COMMENT_RE.sub("", md_text))
    builder = DocumentBuilder()
    builder.parse(md_text)
    html_output = builder.render()

    logger.info("Converted legal markdown to HTML nodes=%s", len(builder.nodes))

    return html_output
