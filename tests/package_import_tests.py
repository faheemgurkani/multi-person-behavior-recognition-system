import mmcv
import torch
from mmaction.apis import init_recognizer, inference_recognizer
import os

# To use mmaction2 for action recognition, there happens to several compatibility issues that needs to resolved; especially, in regards to it's useage of the mmcv package; followed by mac (Apple Silicon) related compatibility issues, with some of the older versions of mmcv package.

# Therefore, currently working on this issue.