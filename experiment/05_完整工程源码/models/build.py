from models.base import Classifier
from modules.layers import SampleNorm,AntiAlias
AUG=('TA','TPA','CNNA')
def build(group):
    if group not in ('CNN','CNNA','T','TP','TPA','TA','A','B','AB','AR'):raise ValueError(group)
    model=Classifier(group not in ('CNN','CNNA'),group in ('TP','TPA'))
    if group in ('B','AB'):
        model.conv[1]=SampleNorm(16)
        model.conv[4]=SampleNorm(32)
    if group in ('A','AB','AR'):
        model.conv[6]=AntiAlias('replicate' if group=='AR' else 'reflect')
    if model.enc:model.attn.capture=False
    return model
def macs(group):
    if group not in ('CNN','CNNA','T','TP','TPA','TA','A','B','AB','AR'):raise ValueError(group)
    return 304448+(0 if group in ('CNN','CNNA') else 147456)+(4608 if group in ('A','AB','AR') else 0)
