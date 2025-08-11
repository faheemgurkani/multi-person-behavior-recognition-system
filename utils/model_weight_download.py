from mmaction.utils import get_model



ckpt_path = get_model('stgcn_kinetics-skeleton', modelzoo=True)

print("Downloaded checkpoint:", ckpt_path)
