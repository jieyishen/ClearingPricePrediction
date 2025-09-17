import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from pathlib import Path

class GeneratorAgent:
    def __init__(self, unit_id, capacity, coal_consumption, power_consumption_rate, coal_price, total_market_capacity):
        self.unit_id, self.capacity = unit_id, capacity
        self.effective_marginal_cost = ((coal_consumption * 1000) * coal_price) / (1 - power_consumption_rate)
        
        # 基于自身成本决定基础策略
        if self.effective_marginal_cost < 400: # 低成本基荷机组
            self.base_learning_rate = 0.01
            self.markup_cap = 0.25
        else: # 高成本峰荷机组
            self.base_learning_rate = 0.05
            self.markup_cap = 0.60
            
        self.markup = np.random.uniform(0.01, 0.1)
        
        # 定义市场松紧的阈值 (需求占总容量的百分比)
        self.demand_tight_threshold = 0.8 * total_market_capacity
        self.demand_loose_threshold = 0.6 * total_market_capacity
        
    def generate_bid(self):
        base_price = self.effective_marginal_cost * (1 + self.markup)
        # 引入报价扰动，打破价格的完全一致性
        noise = np.random.uniform(-0.02, 0.02)
        noisy_price = base_price * (1 + noise)
        constrained_price = np.clip(noisy_price, -80,1300)
        return (constrained_price, self.capacity)

    def update_strategy(self, was_dispatched, current_demand):
        # 让学习策略对市场需求敏感
        learning_rate = self.base_learning_rate
        
        if was_dispatched:
            if current_demand > self.demand_tight_threshold:
                # 市场紧张时中标，大胆提价
                learning_rate *= 5.0 
            # 市场正常时中标，正常提价
            self.markup *= (1 + learning_rate)
        else:
            if current_demand < self.demand_loose_threshold:
                # 市场宽松时未中标，说明报价太高，必须大幅降价
                learning_rate *= 5.0
            # 正常未中标，正常降价
            self.markup *= (1 - learning_rate)
            
        self.markup = np.clip(self.markup, 0.0, self.markup_cap)
        
# --- 2. 定义市场环境类 ---
class MarketEnvironment:
    def clear_market(self, demand, bids_with_ids):
        """
        执行市场出清
        :param demand: 当前市场总需求 (MW)
        :param bids_with_ids: 带有agent ID的报价列表 [(agent_id, (price, capacity))]
        :return: (出清价格, 中标机组ID列表)
        """
        if demand <= 0:
            return 0, []

        # 按价格从低到高排序
        sorted_bids = sorted(bids_with_ids, key=lambda x: x[1][0])

        cumulative_capacity = 0
        dispatched_agents_ids = []
        clearing_price = 0

        for agent_id, (price, capacity) in sorted_bids:
            cumulative_capacity += capacity
            dispatched_agents_ids.append(agent_id)
            clearing_price = price
            if cumulative_capacity >= demand:
                break
        
        # 如果所有机组都上了还不够需求（不太可能，但作为健壮性处理），价格为最高报价
        if cumulative_capacity < demand:
            if sorted_bids:
                clearing_price = sorted_bids[-1][1][0]
        
        return clearing_price, dispatched_agents_ids
    
# --- 主流程 ---
# --- 超参数设置 ---
COAL_PRICE = 0.0011 # 元/g，即 1100 元/吨 
LEARNING_RATE = 0.05 # Agent学习率

# --- 数据加载 ---
print("Loading data...")
base_path = Path('d:/OneDrive/aiforscience/data')
price_df = pd.read_csv(base_path /'electricity_price_parsed.csv')
unit_df = pd.read_csv(base_path /'unit.csv')
unit_df["power consumption rate (%)"] = unit_df["power consumption rate (%)"] / 100.0
price_df = price_df[price_df["timestamp"] <= "2023-07-01 00:00:00"]   
train_df = price_df[price_df["timestamp"] < '2023-01-01 ']
test_df = price_df[price_df["timestamp"] >= '2023-01-01']
print(f"Train set size: {len(train_df)}, Test set size: {len(test_df)}")

# --- 初始化 ---
print("Initializing agents and market...")

TOTAL_MARKET_CAPACITY = unit_df['Capacity（MW）'].sum()
agents = []
for _, row in unit_df.iterrows():
    agent = GeneratorAgent(
        unit_id=row['unit ID'],
        capacity=row['Capacity（MW）'],
        coal_consumption=row['coal consumption (g coal/KWh)'],
        power_consumption_rate=row['power consumption rate (%)'],
        coal_price=COAL_PRICE,
        total_market_capacity=TOTAL_MARKET_CAPACITY
    )
    agents.append(agent)
    
market = MarketEnvironment()
print("Initialization complete.")

# 训练阶段
print("Starting training phase...")
for _, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Training"):
    current_demand = row['demand']
    bids_with_ids = [(agent.unit_id, agent.generate_bid()) for agent in agents]
    _, dispatched_ids = market.clear_market(current_demand, bids_with_ids)
    dispatched_id_set = set(dispatched_ids)
    for agent in agents:
        # 将当前需求传入学习函数
        agent.update_strategy(agent.unit_id in dispatched_id_set, current_demand)
print("Training finished.")

 # --- 预测阶段 ---
print("Starting prediction phase...")
predictions = []
for index, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
    current_demand = row['demand']
    
    # 1. Agent使用训练好的策略生成报价 (不更新)
    bids_with_ids = [(agent.unit_id, agent.generate_bid()) for agent in agents]
    
    # 2. 市场出清得到预测价格
    predicted_price, _ = market.clear_market(current_demand, bids_with_ids)
    predictions.append(predicted_price)
    
# --- 评估 ---
print("Prediction finished. Evaluating results...")
test_df['predicted_price'] = predictions

# 计算评估指标
actual = test_df['clearing price (CNY/MWh)']
predicted = test_df['predicted_price']

mae = np.mean(np.abs(actual - predicted))
rmse = np.sqrt(np.mean((actual - predicted)**2))
mape = np.mean(np.abs((actual - predicted) / actual)) * 100

print(f"\nEvaluation Metrics on Test Set:")
print(f"MAE: {mae:.2f} CNY/MWh")
print(f"RMSE: {rmse:.2f} CNY/MWh")
print(f"MAPE: {mape:.2f} %")

# --- 可视化 ---
plt.figure(figsize=(15, 7))
plt.plot(test_df['timestamp'], test_df['clearing price (CNY/MWh)'], label='Actual Price', alpha=0.8)
plt.plot(test_df['timestamp'], test_df['predicted_price'], label='Predicted Price (ABM)', alpha=0.8)
plt.title('Actual vs. Predicted Clearing Price')
plt.xlabel('Date')
plt.ylabel('Price (CNY/MWh)')
plt.legend()
plt.grid(True)
plt.show()


# 结果记录：
# Evaluation Metrics on Test Set:
# MAE: 168.74 CNY/MWh
# RMSE: 205.61 CNY/MWh
# MAPE: 258.48 %