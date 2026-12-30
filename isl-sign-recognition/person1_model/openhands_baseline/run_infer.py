import omegaconf
from openhands.apis.inference import InferenceModel

cfg = omegaconf.OmegaConf.load("C:/Users/prajakta singh/OneDrive/openhands_work/include_lstm/include/lstm/config.yaml")
model = InferenceModel(cfg=cfg)
model.init_from_checkpoint_if_available()
model.compute_test_accuracy()