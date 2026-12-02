import os
import re
import unittest

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.image import image_quality, perceptual_hash, normalization_parameters, normalize_images
from src.notebook import render_table
from src.time_series import phillips_perron, causal_stl_features, calendar_rolling_features


# kiểm tra các phép tính dễ sai và điều kiện không đọc dữ liệu tương lai
class PipelineTests(unittest.TestCase):
    # nhãn hàng nằm cùng hàng với tên cột, dữ liệu số chỉ đổi cách hiển thị
    def test_notebook_table_formats_labels_and_percentages(self):
        counts = pd.DataFrame(
            {"count": [5207, 96], "ratio": [0.743857, 0.013714]},
            index=pd.Index(["No Finding", "<rare>"], name="label"),
        )
        html = render_table(counts, "Class counts", index_label="Class", percent_columns=("ratio",))
        header = html.split("<thead>", 1)[1].split("</thead>", 1)[0]
        self.assertEqual(header.count("<tr>"), 1)
        self.assertIn(">Class</th>", header)
        self.assertEqual(re.findall(r"text-align:(left|right)", header), ["left", "right", "right"])
        self.assertIn("5.207</td>", html)
        self.assertIn("74,39%</td>", html)
        self.assertIn("&lt;rare&gt;", html)
        self.assertEqual(counts.loc["No Finding", "ratio"], 0.743857)

    def test_notebook_table_aligns_each_header_with_its_column_without_index(self):
        values = pd.DataFrame({"method": ["Linear"], "score": [0.5], "passed": [True]})
        html = render_table(values, "Mixed columns")
        header, body = html.split("</thead>", 1)
        expected = ["left", "right", "left"]
        self.assertEqual(re.findall(r"text-align:(left|right)", header.split("<thead>", 1)[1]), expected)
        self.assertEqual(re.findall(r"text-align:(left|right)", body), expected)

    def test_notebook_table_shows_daily_dates_without_midnight(self):
        times = pd.date_range("2016-12-23", periods=2, name="date")
        table = pd.DataFrame({"Value": [1, 2]}, index=times)
        html = render_table(table, "Daily features")
        self.assertIn('<time datetime="2016-12-23" style="white-space:nowrap">2016-12-23</time>', html)
        self.assertNotIn("00:00:00", html)

    # đối chiếu PP với ví dụ dữ liệu macrodata trong tài liệu arch
    def test_phillips_perron_reference(self):
        macrodata = sm.datasets.macrodata.load().data
        inflation = np.diff(np.log(macrodata["cpi"]))
        statistic, pvalue, bandwidth = phillips_perron(inflation)
        self.assertAlmostEqual(statistic, -8.1356, places=4)
        self.assertEqual(bandwidth, 15)
        self.assertLess(pvalue, 0.001)

    # ảnh giống nhau phải có SSIM bằng một và PSNR vô hạn
    def test_identical_image_quality(self):
        generator = np.random.default_rng(42)
        image = generator.integers(0, 256, size=(64, 64), dtype=np.uint8)
        similarity, psnr = image_quality(image, image.copy())
        self.assertAlmostEqual(similarity, 1.0)
        self.assertTrue(np.isinf(psnr))
        self.assertEqual(perceptual_hash(image), perceptual_hash(image.copy()))

    # thay đổi ảnh test không được làm thay đổi tham số chuẩn hóa train
    def test_normalization_uses_training_parameters(self):
        train_images = np.arange(48, dtype=np.float32).reshape(2, 4, 6, 1)
        parameters = normalization_parameters(train_images)
        test_images = np.full((1, 4, 6, 1), 200, dtype=np.float32)
        transformed = normalize_images(test_images, "global_zscore", parameters)
        expected = (200 - train_images.mean()) / train_images.std()
        np.testing.assert_allclose(transformed, expected)

    # thống kê cộng qua nhiều batch phải khớp trung bình và độ lệch chuẩn toàn train
    def test_normalization_across_multiple_batches(self):
        generator = np.random.default_rng(42)
        images = generator.integers(0, 256, size=(259, 8, 8, 3), dtype=np.uint8)
        parameters = normalization_parameters(images)
        self.assertAlmostEqual(parameters["global_mean"], float(images.mean()))
        self.assertAlmostEqual(parameters["global_std"], float(images.std()))
        expected_mean = images.mean(axis=(0, 1, 2), keepdims=True)
        expected_std = images.std(axis=(0, 1, 2), keepdims=True)
        np.testing.assert_allclose(parameters["channel_mean"], expected_mean)
        np.testing.assert_allclose(parameters["channel_std"], expected_std)

    # sửa các phiên tương lai không được thay đổi đặc trưng của các phiên trước
    def test_features_do_not_read_future_prices(self):
        index = pd.bdate_range("2020-01-01", periods=100)
        values = 50 + np.arange(100) * 0.1 + np.sin(np.arange(100))
        original = pd.Series(values, index=index)
        changed = original.copy()
        changed.iloc[85:] += 1000
        first_calendar = calendar_rolling_features(original)
        second_calendar = calendar_rolling_features(changed)
        pd.testing.assert_frame_equal(first_calendar.iloc[:85], second_calendar.iloc[:85])
        first_stl = causal_stl_features(original)
        second_stl = causal_stl_features(changed)
        pd.testing.assert_frame_equal(first_stl.iloc[:85], second_stl.iloc[:85])


if __name__ == "__main__":
    unittest.main()
