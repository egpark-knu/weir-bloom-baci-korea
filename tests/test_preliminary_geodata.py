"""Replay the shipped inventory through the offline geodata pipeline."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pyproj import Transformer
from scripts import preliminary_geodata_check as geo

class WeirInventoryTests(unittest.TestCase):
    def test_current_inventory_projects_all_sites(self):
        inventory = json.loads(geo.INVENTORY_PATH.read_text(encoding="utf-8"))
        gdf = geo.load_weirs()
        self.assertEqual(len(gdf), 16)
        self.assertEqual(gdf.name_kr.tolist(), [row["name_kr"] for row in inventory])
        self.assertEqual(gdf.crs.to_epsg(), 5186)
        x, y = Transformer.from_crs(4326, 5186, always_xy=True).transform(
            [w["lon"] for w in inventory], [w["lat"] for w in inventory])
        np.testing.assert_allclose(gdf.geometry.x, x, atol=1e-6, rtol=0)
        np.testing.assert_allclose(gdf.geometry.y, y, atol=1e-6, rtol=0)

    def test_projected_buffers_are_five_km(self):
        gdf = geo.load_weirs()
        buffers = geo.create_buffers(gdf, 5000)
        self.assertEqual(len(buffers), 16)
        np.testing.assert_allclose(buffers.geometry.centroid.x, gdf.geometry.x, atol=1e-6, rtol=0)
        np.testing.assert_allclose(buffers.geometry.centroid.y, gdf.geometry.y, atol=1e-6, rtol=0)
        np.testing.assert_allclose(buffers.geometry.area, np.pi * 5000 ** 2, rtol=.002)

    def test_local_pipeline_exports_inventory_when_optional_layers_absent(self):
        inventory = json.loads(geo.INVENTORY_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(geo, "GEODATA_DIR", root / "empty"), patch.object(geo, "OUTPUT_PATH", root / "output"):
                result = geo.main()
            csv = pd.read_csv(root / "output" / "geodata_check_summary.csv", encoding="utf-8-sig")
            expected = [row["name_kr"] for row in inventory]
            self.assertEqual(result.weir.tolist(), expected)
            self.assertEqual(csv.weir.tolist(), expected)

    def test_legacy_nested_coordinates_still_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "inventory.json"
            p.write_text(json.dumps({"weirs": [{"name_kr": "fixture", "coordinates": {"longitude": 127.5, "latitude": 37.4}}]}))
            with patch.object(geo, "INVENTORY_PATH", p):
                result = geo.load_weirs()
            original = result.to_crs(4326).geometry.iloc[0]
            self.assertAlmostEqual(original.x, 127.5)
            self.assertAlmostEqual(original.y, 37.4)

if __name__ == "__main__":
    unittest.main()
