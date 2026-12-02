from html import escape
from numbers import Integral
import re

import pandas as pd
from IPython.display import HTML, display

from src.common import ROOT


NUMBER_SEPARATORS = str.maketrans(",.", ".,")
TABLE_BORDER = "var(--pst-color-border, var(--jp-border-color2, #d0d7de))"
CELL_STYLE = f"padding:.5rem .75rem;border:0;border-bottom:1px solid {TABLE_BORDER};vertical-align:top"


# đọc bảng do thí nghiệm vừa lưu, giữ đủ độ chính xác cho các phép tính
def read_metrics(name):
    return pd.read_csv(ROOT / "results" / "metrics" / f"{name}.csv", index_col=0)


# giữ giá trị nhỏ ở dạng khoa học để p-value không bị làm tròn thành 0
def format_number(value):
    if isinstance(value, Integral):
        return f"{value:,}".translate(NUMBER_SEPARATORS)
    if 0 < abs(value) < 0.001:
        return f"{value:.2e}".replace(".", ",")
    return f"{value:,.4f}".rstrip("0").rstrip(".").translate(NUMBER_SEPARATORS)


# định dạng một cột mà không thay đổi giá trị gốc trong DataFrame
def format_cell(value, *, numeric=False, percent=False):
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return "—"
    if percent:
        return f"{value:.2%}".replace(".", ",")
    if numeric:
        return format_number(value)
    return escape(str(value))


# giữ ngày phiên trên một dòng khi bảng cuộn ngang trên điện thoại
def format_row_label(label):
    if isinstance(label, pd.Timestamp) and label.tzinfo is None and label == label.normalize():
        label = label.date()
    text = escape(str(label))
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return f'<time datetime="{text}" style="white-space:nowrap">{text}</time>'
    return text


# tạo một hàng tiêu đề, giữ nhãn hàng và căn phải dữ liệu số
def render_table(table, caption, *, index_label=None, percent_columns=()):
    has_index = index_label is not None or not isinstance(table.index, pd.RangeIndex) or table.index.name is not None
    columns = [" · ".join(map(str, label)) if isinstance(label, tuple) else str(label) for label in table.columns]
    index_label = index_label or table.index.name or "Hạng mục"
    headers = [str(index_label), *columns] if has_index else columns
    numeric = [
        pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
        for dtype in table.dtypes
    ]
    percentages = [column in percent_columns for column in table.columns]
    alignments = ["right" if is_numeric else "left" for is_numeric in numeric]
    header_alignments = ["left", *alignments] if has_index else alignments
    cell_styles = [
        f"{CELL_STYLE};text-align:{alignment}" + (";white-space:nowrap" if is_numeric else "")
        for alignment, is_numeric in zip(alignments, numeric, strict=True)
    ]
    header = "".join(
        f'<th scope="col" style="{CELL_STYLE};text-align:{alignment};font-weight:600">{escape(label)}</th>'
        for label, alignment in zip(headers, header_alignments, strict=True)
    )
    rows = []
    for label, values in zip(table.index, table.itertuples(index=False, name=None)):
        cells = [
            f'<td style="{style}">{format_cell(value, numeric=is_numeric, percent=percent)}</td>'
            for value, style, is_numeric, percent in zip(values, cell_styles, numeric, percentages)
        ]
        if has_index:
            cells.insert(
                0,
                f'<th scope="row" style="{CELL_STYLE};text-align:left;font-weight:500">{format_row_label(label)}</th>',
            )
        rows.append("<tr>" + "".join(cells) + "</tr>")
    caption = escape(caption)
    return (
        f'<figure class="result-table-wrap" style="margin:1rem 0 1.75rem">'
        f'<div class="result-table-scroll" style="overflow-x:auto" tabindex="0" role="region" aria-label="{caption}">'
        f'<table class="result-table" style="width:100%;border-collapse:collapse;margin:0">'
        f'<caption style="caption-side:top;text-align:left;padding:0 0 .55rem;font-weight:600">{caption}</caption>'
        f'<thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></figure>'
    )


# dùng cùng định dạng trong Jupyter và khi build báo cáo
def show_table(table, caption, *, index_label=None, percent_columns=()):
    display(HTML(render_table(table, caption, index_label=index_label, percent_columns=percent_columns)))


# đưa biểu đồ lên trước phần nhật ký để giữ trang gọn và vẫn tra được số liệu in ra
def show_run(run):
    for output in run.outputs:
        output.display()
    if run.stdout.strip():
        display(HTML(
            '<details class="run-log"><summary>Nhật ký thực thi và số liệu chi tiết</summary>'
            f'<pre>{escape(run.stdout.strip())}</pre></details>'
        ))
