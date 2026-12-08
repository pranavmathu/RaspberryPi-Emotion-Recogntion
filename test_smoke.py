import json
import threading
import urllib.request

import numpy as np
import pytest

import config
from common.constants import FEATURE_DIM, build_features, feature_names, normalize_emotion
from iot.controller import DryRunBulb, IoTController, PresetManager
from iot.server import make_server
from realtime.smoothing import EMASmoother


def test_feature_layout():
    p, i = np.arange(17), np.arange(17) + 100
    f = build_features(p, i)
    assert f.shape == (FEATURE_DIM,) and f[0] == 0 and f[1] == 100 and f[2] == 1
    assert len(feature_names()) == 34
    assert build_features(np.zeros((5, 17)), np.zeros((5, 17))).shape == (5, 34)


def test_normalize_and_ema():
    assert normalize_emotion("Happy") == "happiness" and normalize_emotion("zzz") is None
    s = EMASmoother(0.5)
    assert s.update([1.0])[0] == 1.0 and s.update([0.0])[0] == 0.5


def test_presets_and_server():
    pm = PresetManager(config.PRESETS_PATH)
    assert pm.name_for("sadness") == "happy" and pm.name_for("anger") == "relax"
    srv = make_server("127.0.0.1", 0, IoTController(DryRunBulb(), pm))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/emotion"
    req = urllib.request.Request(url, data=json.dumps({"emotion": "sadness"}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    assert json.loads(urllib.request.urlopen(req).read())["preset"] == "happy"
    srv.shutdown()


def test_torch_parts():
    torch = pytest.importorskip("torch")
    from au_detection.losses import AULoss
    from au_detection.model import DualHeadAUNet
    from emotion.model import EmotionMLP
    m = DualHeadAUNet(pretrained=False)
    m.train()
    pl, it = m(torch.randn(2, 3, 224, 224))
    assert pl.shape == (2, 17) and it.shape == (2, 17) and it.min() >= 0 and it.max() <= 1
    loss = AULoss()(pl, it, torch.randint(0, 2, (2, 17)).float(), torch.rand(2, 17), per_sample=True)
    assert loss.shape == (2,)
    assert EmotionMLP(num_classes=3)(torch.randn(4, 34)).shape == (4, 3)
