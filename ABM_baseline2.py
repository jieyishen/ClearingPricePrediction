import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# --- 1. [核心修改] 定义具有角色分化的主体 ---
class GeneratorAgent:
    # [修改] 构造函数参数变化: 增加 utilization_hour, 移除 total_market_capacity
    def __init__(self, unit_id, capacity, utilization_hour, coal_consumption, power_consumption_rate, coal_price):
        self.unit_id, self.capacity = unit_id, capacity
        base_emc = ((coal_consumption * 1000) * coal_price) / (1 - power_consumption_rate)

        # ##################################################################
        # ###############        【核心改进：角色分化】        ###############
        # 基于年利用小时数，对Agent进行分类
        if utilization_hour < 2500: # 年利用小时数极低 -> 定义为“调峰机组”
            self.role = 'PEAKER'
            # 1. 人为增加巨额成本，模拟其高昂的燃料/启停成本
            self.effective_marginal_cost = base_emc + 300 
            # 2. 赋予其激进的、高风险高回报的策略
            self.learning_rate = 0.01
            self.markup_cap = 1.5  # 利润上限高达150%
        else: # 正常运行的机组 -> 定义为“基荷机组”
            self.role = 'BASELOAD'
            self.effective_marginal_cost = base_emc
            # 3. 赋予其相对保守的策略
            self.learning_rate = 0.002
            self.markup_cap = 0.35 # 利润上限为35%
        # ##################################################################

        self.markup = np.random.uniform(0.01, 0.1)

    def generate_bid(self):
        base_price = self.effective_marginal_cost * (1 + self.markup)
        noise = np.random.uniform(-0.01, 0.01)
        noisy_price = base_price * (1 + noise)
        return (noisy_price, self.capacity)

    # [修改] 学习策略简化，不再需要根据demand调整
    def update_strategy(self, was_dispatched):
        if was_dispatched:
            self.markup *= (1 + self.learning_rate)
        else:
            self.markup *= (1 - self.learning_rate)
        self.markup = np.clip(self.markup, 0.0, self.markup_cap)

# --- 2. 定义市场环境类 (无变动) ---
class MarketEnvironment:
    def clear_market(self, demand, bids_with_ids):
        if demand <= 0: return 0, []
        sorted_bids = sorted(bids_with_ids, key=lambda x: x[1][0])
        cumulative_capacity, dispatched_agents_ids, clearing_price = 0, [], 0
        for agent_id, (price, capacity) in sorted_bids:
            cumulative_capacity += capacity
            dispatched_agents_ids.append(agent_id)
            clearing_price = price
            if cumulative_capacity >= demand: break
        if cumulative_capacity < demand and sorted_bids:
            clearing_price = sorted_bids[-1][1][0]
        return clearing_price, dispatched_agents_ids

# --- 主流程 ---

# --- 超参数设置 (无变动) ---
COAL_PRICE = 0.0011

# --- 数据加载 ---
print("Loading data...")
base_path = Path('d:/OneDrive/aiforscience/data')
price_df = pd.read_csv(base_path /'electricity_price_parsed.csv')
unit_df = pd.read_csv(base_path /'unit.csv')
unit_df["power consumption rate (%)"] = unit_df["power consumption rate (%)"] / 100.0

# --- 时间划分 (无变动) ---
price_df['timestamp'] = pd.to_datetime(price_df['timestamp']) # 确保时间列是datetime类型
full_price_df = price_df[price_df["timestamp"] <= "2023-07-01 00:00:00"].copy()
train_df = full_price_df[full_price_df["timestamp"] < '2023-01-01'].copy()
test_df = full_price_df[full_price_df["timestamp"] >= '2023-01-01'].copy()
print(f"Train set size: {len(train_df)}, Test set size: {len(test_df)}")

# --- 初始化 ---
print("Initializing agents with role differentiation...")
agents = []
# [修改] 使用iterrows()并通过列的全名访问，以确保代码的健壮性
for index, row in unit_df.iterrows():
    agent = GeneratorAgent(
        unit_id=row['unit ID'],
        capacity=row['Capacity（MW）'],
        utilization_hour=row['utilization hour (h)'], # [新增] 传入角色识别的关键参数
        coal_consumption=row['coal consumption (g coal/KWh)'],
        power_consumption_rate=row['power consumption rate (%)'],
        coal_price=COAL_PRICE
    )
    agents.append(agent)

# [新增] 打印角色分配统计，让你了解模型构成
peaker_count = sum(1 for agent in agents if agent.role == 'PEAKER')
print(f"Total agents: {len(agents)}. Identified {peaker_count} PEAKER units.")
    
market = MarketEnvironment()

# --- 训练阶段 ---
print("Starting training phase...")
# [修改] 保持和你预测阶段一致的iterrows用法，更稳健
for index, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Training"):
    current_demand = row['demand']
    bids_with_ids = [(agent.unit_id, agent.generate_bid()) for agent in agents]
    _, dispatched_ids = market.clear_market(current_demand, bids_with_ids)
    dispatched_id_set = set(dispatched_ids)
    for agent in agents:
        # [修改] 调用简化后的学习函数，不再传入current_demand
        agent.update_strategy(agent.unit_id in dispatched_id_set)
print("Training finished.") 
 
# --- 预测阶段 ---
print("Starting prediction phase...")
predictions = []
for index, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
    current_demand = row['demand']
    bids_with_ids = [(agent.unit_id, agent.generate_bid()) for agent in agents]
    predicted_price, _ = market.clear_market(current_demand, bids_with_ids)
    predictions.append(predicted_price)

# --- [新增] 评估与可视化 ---
print("Prediction finished. Evaluating results...")
test_df['predicted_price'] = predictions
# [修改] 使用 price_df 中原始的列名
actual = test_df['clearing price (CNY/MWh)']
predicted = test_df['predicted_price']

valid_indices = actual > 1
mse = mean_squared_error(actual[valid_indices], predicted[valid_indices])
rmse = np.sqrt(mse)

print(f"\nEvaluation Metrics on Test Set:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

# --- 可视化 ---
plt.figure(figsize=(15, 7))
plt.plot(test_df['timestamp'], actual, label='Actual Price', alpha=0.7, linewidth=1.5)
plt.plot(test_df['timestamp'], predicted, label='Predicted Price (ABM)', alpha=0.8, linestyle='-', linewidth=1.5)
plt.title('Actual vs. Predicted Clearing Price with Role-Based Agents')
plt.xlabel('Date')
plt.ylabel('Price (CNY/MWh)')
plt.legend()
plt.grid(True)
plt.ylim(-50, 1500)
plt.show()