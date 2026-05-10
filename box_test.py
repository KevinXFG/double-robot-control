import numpy as np
d=np.load("track1_with_obj_phased.npz")
z=d["object_pos_w"][:,2]
print("z_min=", z.min(), "z0=", z[0])