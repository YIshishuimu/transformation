import numpy as np
from scipy.spatial.transform import Rotation as R

class PoseTransformerQuat:
    def __init__(self):
        """
        初始化位姿变换类（四元数版本）
        四元数不需要指定旋转顺序，也不区分角度/弧度，所以初始化不需要参数
        """
        pass

    def _pose_to_matrix(self, x, y, z, qx, qy, qz, qw):
        """内部方法：将 坐标+四元数 转换为 4x4 矩阵"""
        T = np.eye(4)
        # 提取并设置 3x3 旋转矩阵 (注意 scipy 默认四元数格式是 [x, y, z, w])
        T[:3, :3] = R.from_quat([qx, qy, qz, qw]).as_matrix()
        # 提取并设置 3x1 平移向量
        T[:3, 3] = [x, y, z]
        return T

    def _matrix_to_pose(self, T):
        """内部方法：将 4x4 矩阵 转换为 坐标+四元数"""
        # 提取平移
        x, y, z = T[:3, 3]
        # 提取旋转并转为四元数 [qx, qy, qz, qw]
        quat = R.from_matrix(T[:3, :3]).as_quat()
        qx, qy, qz, qw = quat
        return x, y, z, qx, qy, qz, qw

    def apply_matrix_to_pose(self, current_pose, transform_matrix):
        """
        【核心功能函数】
        输入坐标和四元数，输入 transformation matrix，输出改变后的坐标和四元数
        
        :param current_pose: 元组或列表 (x, y, z, qx, qy, qz, qw)
        :param transform_matrix: 4x4 的 numpy 数组 (Transformation Matrix)
        :return: 变换后的新位姿元组 (x_new, y_new, z_new, qx_new, qy_new, qz_new, qw_new)
        """
        # 1. 将输入的 当前坐标和四元数 转换为 4x4 矩阵
        T_current = self._pose_to_matrix(*current_pose)
        
        # 2. 应用变换矩阵 (使用矩阵乘法)
        T_new = transform_matrix @ T_current
        
        # 3. 将得到的新 4x4 矩阵，重新解析为 坐标和四元数
        new_pose = self._matrix_to_pose(T_new)
        
        # 4. 把 numpy 数组转回纯 Python 列表，再转成元组打印
        # 四元数通常需要更高的精度，所以这里保留了 4 位小数
        clean_pose = tuple(np.round(new_pose, 4).tolist())
        print(f"干净的输出 (x, y, z, qx, qy, qz, qw): {clean_pose}")
        
        return new_pose