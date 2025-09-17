import pickle
import numpy as np

# 加载保存的Q-Tables
with open("q_tables_shaped.pkl", "rb") as f:
    trained_q_tables = pickle.load(f)

print(f"成功加载了 {len(trained_q_tables)} 个Agent的Q-Table。")

# --- 让我们来检查一下第10号Agent的大脑 (假设它是一个调峰机组) ---
agent_10_brain = trained_q_tables[10]

print(f"\n--- 检查Agent 10的大脑 ---")
print(f"该Agent学会了 {len(agent_10_brain)} 种不同的市场状态。")

# 定义一个我们关心的“尖峰时刻”状态
peak_state = (5, 3) # (需求=极端, 时段=晚高峰)

if peak_state in agent_10_brain:
    q_values = agent_10_brain[peak_state]
    best_action_index = np.argmax(q_values)
    
    print(f"\n在'尖峰时刻' {peak_state}：")
    print(f"  - Q值列表为: {q_values}")
    print(f"  - 它学到的最优动作是: Action {best_action_index}")
else:
    print(f"\n在'尖峰时刻' {peak_state}，该Agent似乎没有学习到相关策略。")
