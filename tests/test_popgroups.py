import numpy as np
import pandas as pd

from sapr.popgroups import group_of, interaction_groups, list_dist, user_profiles


def test_interaction_groups_share_cutoffs_and_ties():
    counts = pd.Series([10, 10, 30, 30, 20], index=[5, 4, 3, 2, 1])  # total 100
    g = interaction_groups(counts)
    # sorted: 2(30),3(30),1(20),4(10),5(10) -> cum .30,.60,.80,.90,1.0
    assert g[2] == 1 and g[3] == 1 and g[1] == 1 and g[4] == 2 and g[5] == 2
    counts2 = pd.Series([20, 60, 20], index=[1, 2, 3])               # cum .60(2), .80(1), 1.0(3)
    assert interaction_groups(counts2).to_dict() == {2: 1, 1: 1, 3: 2}


def test_head_when_cumulative_share_small():
    counts = pd.Series([20] + [1] * 80, index=range(81))            # item 0 = 20%
    assert interaction_groups(counts)[0] == 0


def test_group_of_unknown_default_mid():
    g = pd.Series([0, 2], index=[10, 20], dtype=np.int8)
    assert group_of(np.array([10, 20, 99]), g).tolist() == [0, 2, 1]


def test_user_profiles_and_list_dist():
    g = pd.Series([0, 1, 2], index=[1, 2, 3], dtype=np.int8)
    pos = pd.DataFrame(dict(userId=[7, 7, 7, 7], movieId=[1, 2, 2, 3]))
    P, n = user_profiles(pos, g, np.array([7, 8]))
    assert np.allclose(P[0], [0.25, 0.5, 0.25]) and n.tolist() == [4, 0] and np.allclose(P[1], 0)
    assert np.allclose(list_dist(np.array([1, 3, -1]), g), [0.5, 0, 0.5])
