import re
import pandas as pd
import numpy as np

def parse_data_file(filename):
    """解析数据文件并提取无人机参数"""
    data = []
    
    with open(filename, 'r', encoding='utf-8') as file:
        content = file.read()
    
    # 按空行分割记录
    records = content.split('\n\n')
    
    for record in records:
        if not record.strip():
            continue
            
        lines = record.strip().split('\n')
        if len(lines) < 8:  # 确保有足够的数据行
            continue
            
        # 初始化记录字典
        record_data = {}
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # 提取无人机编号
            if 'FY' in line and '最优飞行方向θ' in line:
                drone_id = re.search(r'FY[123]', line).group()
                record_data['无人机编号'] = drone_id
                
                # 提取θ值
                theta_match = re.search(r'(\d+\.?\d*)\s*rad', line)
                if theta_match:
                    record_data['最优飞行方向θ(rad)'] = float(theta_match.group(1))
            
            # 提取速度
            elif '最优飞行速度v' in line:
                v_match = re.search(r'(\d+\.?\d*)\s*m/s', line)
                if v_match:
                    record_data['最优飞行速度v(m/s)'] = float(v_match.group(1))
            
            # 提取投放时间
            elif '最优投放时间t_drop' in line:
                t_drop_match = re.search(r'(\d+\.?\d*)\s*s', line)
                if t_drop_match:
                    record_data['最优投放时间t_drop(s)'] = float(t_drop_match.group(1))
            
            # 提取起爆延迟
            elif '最优起爆延迟t_delay' in line:
                t_delay_match = re.search(r'(\d+\.?\d*)\s*s', line)
                if t_delay_match:
                    record_data['最优起爆延迟t_delay(s)'] = float(t_delay_match.group(1))
            
            # 提取最大遮蔽时长
            elif '最大遮蔽时长' in line:
                duration_match = re.search(r'(\d+\.?\d*)\s*s', line)
                if duration_match:
                    record_data['最大遮蔽时长(s)'] = float(duration_match.group(1))
            
            # 提取开始遮蔽时间
            elif '开始遮蔽时间' in line:
                start_match = re.search(r'(\d+\.?\d*)\s*s', line)
                if start_match:
                    record_data['开始遮蔽时间(s)'] = float(start_match.group(1))
            
            # 提取结束遮蔽时间
            elif '结束遮蔽时间' in line:
                end_match = re.search(r'(\d+\.?\d*)\s*s', line)
                if end_match:
                    record_data['结束遮蔽时间(s)'] = float(end_match.group(1))
            
            # 提取投放点坐标
            elif '投放点坐标' in line:
                coord_match = re.search(r'\[(.*?)\]', line)
                if coord_match:
                    coords = coord_match.group(1).split()
                    coords = [float(x) for x in coords]
                    record_data['投放点X(m)'] = coords[0]
                    record_data['投放点Y(m)'] = coords[1]
                    record_data['投放点Z(m)'] = coords[2]
            
            # 提取起爆点坐标
            elif '起爆点坐标' in line:
                coord_match = re.search(r'\[(.*?)\]', line)
                if coord_match:
                    coords = coord_match.group(1).split()
                    coords = [float(x) for x in coords]
                    record_data['起爆点X(m)'] = coords[0]
                    record_data['起爆点Y(m)'] = coords[1]
                    record_data['起爆点Z(m)'] = coords[2]
        
        # 只有当记录包含所有必要字段时才添加
        if len(record_data) >= 10:  # 确保有足够的字段
            data.append(record_data)
    
    return data

def create_csv(data, output_filename):
    """创建CSV文件"""
    if not data:
        print("没有找到有效数据")
        return
    
    # 创建DataFrame
    df = pd.DataFrame(data)
    
    # 重新排列列的顺序
    columns_order = [
        '无人机编号',
        '最优飞行方向θ(rad)',
        '最优飞行速度v(m/s)',
        '最优投放时间t_drop(s)',
        '最优起爆延迟t_delay(s)',
        '最大遮蔽时长(s)',
        '开始遮蔽时间(s)',
        '结束遮蔽时间(s)',
        '投放点X(m)',
        '投放点Y(m)',
        '投放点Z(m)',
        '起爆点X(m)',
        '起爆点Y(m)',
        '起爆点Z(m)'
    ]
    
    # 确保所有列都存在
    for col in columns_order:
        if col not in df.columns:
            df[col] = None
    
    # 重新排列列
    df = df[columns_order]
    
    # 保存为CSV
    df.to_csv(output_filename, index=False, encoding='utf-8-sig')
    print(f"数据已保存到 {output_filename}")
    print(f"共处理了 {len(df)} 条记录")
    
    # 显示统计信息
    print("\n数据统计:")
    print(f"FY1记录数: {len(df[df['无人机编号'] == 'FY1'])}")
    print(f"FY2记录数: {len(df[df['无人机编号'] == 'FY2'])}")
    print(f"FY3记录数: {len(df[df['无人机编号'] == 'FY3'])}")
    
    return df

if __name__ == "__main__":
    # 解析数据
    data = parse_data_file('1.txt')
    
    # 创建CSV文件
    df = create_csv(data, '无人机优化数据.csv')
    
    # 显示前几行数据
    if df is not None:
        print("\n前5行数据预览:")
        print(df.head())
