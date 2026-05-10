#进入虚拟环境
conda activate env_isaaclab
#进入这个文件夹
cd whole_body_tracking
#双机器人代码
#训练指令
python scripts/rsl_rl/train.py --task Tracking-Flat-G1-dual --motion_file motions/track2_with_obj_se3_ramp_L069_centerroot_carry.npz --motion_file2 motions/track1_with_obj_se3_ramp_L069_centerroot_carry.npz --headless
#暂时是用的这两个数据集
#play指令
python scripts/rsl_rl/play.py --task Tracking-Flat-G1-dual --num_envs 1 --model_path /home/yqz/whole_body_tracking/logs/rsl_rl/g1_flat/20260227/model_9999.pt   --motion_file  /home/yqz/whole_body_tracking/motions/track2_with_obj_se3_ramp_L069_centerroot_carry.npz   --motion_file2 /home/yqz/whole_body_tracking/motions/track1_with_obj_se3_ramp_L069_centerroot_carry.npz
#单机器人搬箱子代码
python scripts/rsl_rl/train.py --task Tracking-Flat-G1-v0 --motion_file /home/yqz/whole_body_tracking/motions/banxiangzisub3.npz --headless
python scripts/rsl_rl/play.py --task Tracking-Flat-G1-v0  --model_path /home/yqz/whole_body_tracking/logs/rsl_rl/g1_flat/banxiangzi/model_9999.pt --motion_file /home/yqz/whole_body_tracking/motions/banxiangzisub3.npz --num_envs 1
