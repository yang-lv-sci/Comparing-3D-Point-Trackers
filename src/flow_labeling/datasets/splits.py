"""The resource README's source-group split; images stay in one physical tree."""
import math
import numpy as np


def split_scene_groups(scenes,seed=0,val_fraction=.1):
    groups=sorted({scene['group_id'] for scene in scenes})
    shuffled=np.random.default_rng(seed).permutation(groups)
    validation=set(shuffled[:math.ceil(len(groups)*val_fraction)])
    train=[scene for scene in scenes if scene['group_id'] not in validation]
    val=[scene for scene in scenes if scene['group_id'] in validation]
    return train,val


def sampling_recipe():
    return {'category_probabilities':{'hand':.25,'embodied':.25,'articulated':.25,'garments':.25},
            'within_category':'uniform_scene','validation_fraction':.1,'seed':0,
            'split_unit':'source_namespace+original_scene_or_session','physical_validation_copy':False}
