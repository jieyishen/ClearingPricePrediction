import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# --- 1. [核心改进] 引入机组可用性状态 ---
class GeneratorAgent:
    def __init__(self, unit_id, capacity, utilization_hour, coal_consumption, power_consumption_rate, coal_price):
        self.unit_id, self.capacity = unit_id, capacity
        base_emc = ((coal_consumption * 1000) * coal_price) / (1 - power_consumption_rate)

        # 角色分化逻辑 (不变)
        if utilization_hour < 2500:
            self.role = 'PEAKER'
            self.effective_marginal_cost = base_emc + 300
            self.learning_rate, self.markup_cap = 0.01, 1.5
            self.forced_outage_rate = 0.0 # 假设调峰机组更可靠，或其停机影响小
        else:
            self.role = 'BASELOAD'
            self.effective_marginal_cost = base_emc
            self.learning_rate, self.markup_cap = 0.002, 0.35
            # ##################################################################
            # ############# 【核心改进】赋予基荷机组“生病”的概率 #############
            self.forced_outage_rate = 0.05 # 5%的概率在任何时刻发生强制停机
            # ##################################################################
        
        self.markup = np.random.uniform(0.01, 0.1)
        self.is_available = True # [新增] Agent的可用状态

    # [新增] 检查可用性的方法
    def check_availability(self):
        if self.forced_outage_rate > 0:
            if np.random.random() < self.forced_outage_rate:
                self.is_available = False
            else:
                self.is_available = True
        else:
            self.is_available = True

    def generate_bid(self):
        base_price = self.effective_marginal_cost * (1 + self.markup)
        noise = np.random.uniform(-0.01, 0.01)
        return (base_price * (1 + noise), self.capacity)

    def update_strategy(self, was_dispatched):
        if was_dispatched: self.markup *= (1 + self.learning_rate)
        else: self.markup *= (1 - self.learning_rate)
        self.markup = np.clip(self.markup, 0.0, self.markup_cap)

# --- 2. 市场环境类 --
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
COAL_PRICE = 0.0011

print("Loading data...")
base_path = Path('d:/OneDrive/aiforscience/data')
price_df = pd.read_csv(base_path /'electricity_price_parsed.csv')
unit_df = pd.read_csv(base_path /'unit.csv')
unit_df["power consumption rate (%)"] = unit_df["power consumption rate (%)"] / 100.0

price_df['timestamp'] = pd.to_datetime(price_df['timestamp'])
full_price_df = price_df[price_df["timestamp"] <= "2023-07-01 00:00:00"].copy()
train_df = full_price_df[full_price_df["timestamp"] < '2023-01-01'].copy()
test_df = full_price_df[full_price_df["timestamp"] >= '2023-01-01'].copy()
print(f"Train set size: {len(train_df)}, Test set size: {len(test_df)}")

print("Initializing agents with roles and availability...")
agents = [
    GeneratorAgent(
        unit_id=row['unit ID'], capacity=row['Capacity（MW）'],
        utilization_hour=row['utilization hour (h)'],
        coal_consumption=row['coal consumption (g coal/KWh)'],
        power_consumption_rate=row['power consumption rate (%)'],
        coal_price=COAL_PRICE
    ) for index, row in unit_df.iterrows()
]
peaker_count = sum(1 for agent in agents if agent.role == 'PEAKER')
print(f"Total agents: {len(agents)}. Identified {peaker_count} PEAKER units.")
market = MarketEnvironment()

# --- 训练/预测 通用循环函数 ---
def run_simulation_loop(df, is_training=True):
    predictions = [] # 仅在预测时使用
    
    desc = "Training" if is_training else "Predicting"
    for index, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        # [核心改进] 每个时间步开始时，更新所有机组的可用状态
        for agent in agents:
            agent.check_availability()
            
        current_demand = row['demand']
        
        # 只让当前可用的机组参与报价
        available_agents = [agent for agent in agents if agent.is_available]
        bids_with_ids = [(agent.unit_id, agent.generate_bid()) for agent in available_agents]
        
        predicted_price, dispatched_ids = market.clear_market(current_demand, bids_with_ids)
        
        if is_training:
            dispatched_id_set = set(dispatched_ids)
            for agent in available_agents: # 只更新参与了市场的机组
                agent.update_strategy(agent.unit_id in dispatched_id_set)
        else:
            predictions.append(predicted_price)
            
    if not is_training:
        return predictions

# --- 训练阶段 ---
print("Starting training phase...")
run_simulation_loop(train_df, is_training=True)
print("Training finished.") 
 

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
plt.title('Actual vs. Predicted Clearing Price with Supply-Side Uncertainty')
plt.xlabel('Date')
plt.ylabel('Price (CNY/MWh)')
plt.legend()
plt.grid(True)
plt.show()


# 结果记录：
# Evaluation Metrics on Test Set:
# Root Mean Squared Error (RMSE): 170.41