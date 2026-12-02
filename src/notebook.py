from html import escape

import pandas as pd
from IPython.display import HTML, display

from src.common import ROOT


# đọc bảng do thí nghiệm vừa lưu, giữ đủ độ chính xác cho các phép tính
def read_metrics(name):
    return pd.read_csv(ROOT / "results" / "metrics" / f"{name}.csv", index_col=0)


# giữ giá trị nhỏ ở dạng khoa học để p-value không bị làm tròn thành 0
def format_number(value):
    if 0 < abs(value) < 0.001:
        return f"{value:.2e}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


# hiển thị bảng cuộn ngang khi mở notebook hoặc đọc bản HTML trên màn hình nhỏ
def show_table(table, caption):
    markup = table.to_html(classes="result-table", border=0, float_format=format_number, na_rep="—")
    display(HTML(
        f'<figure class="result-table-wrap"><figcaption>{escape(caption)}</figcaption>'
        f'<div class="result-table-scroll" tabindex="0" role="region" aria-label="{escape(caption)}">'
        f'{markup}</div></figure>'
    ))


# đưa biểu đồ lên trước phần nhật ký để giữ trang gọn và vẫn tra được số liệu in ra
def show_run(run):
    for output in run.outputs:
        output.display()
    if run.stdout.strip():
        display(HTML(
            '<details class="run-log"><summary>Nhật ký thực thi và số liệu chi tiết</summary>'
            f'<pre>{escape(run.stdout.strip())}</pre></details>'
        ))
