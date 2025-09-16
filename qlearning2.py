import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import pickle

# --- 1. [核心重构] 引入奖励塑造和精细化状态 ---
class QLearningAgent:
    def __init__(self, unit_id, capacity, utilization_hour, coal_consumption, 
                 power_consumption_rate, coal_price, learning_rate_ql, discount_factor, epsilon):
        
        self.unit_id, self.capacity = unit_id, capacity
        self.lr, self.gamma, self.epsilon = learning_rate_ql, discount_factor, epsilon
        
        base_emc = ((coal_consumption * 1000) * coal_price) / (1 - power_consumption_rate)
        if utilization_hour < 2500:
            self.role = 'PEAKER'
            self.effective_marginal_cost = base_emc + 300
            # [优化] 给予Peaker更极端的报价工具
            self.actions = {0: 0.8, 1: 1.5, 2: 2.5, 3: 4.0} # Markup最高可达400%
        else:
            self.role = 'BASELOAD'
            self.effective_marginal_cost = base_emc
            self.actions = {0: 0.05, 1: 0.15, 2: 0.25, 3: 0.40}
        
        self.action_space_size = len(self.actions)
        self.q_table = {}

    def get_state(self, timestamp, demand):
        """[核心改进 2] 细化状态空间，尤其是高需求区"""
        # 1. 离散化需求水平 (从4级增加到6级)
        if demand < 40000: demand_level = 0   # 极低
        elif demand < 55000: demand_level = 1   # 低
        elif demand < 65000: demand_level = 2   # 中
        elif demand < 75000: demand_level = 3   # 高
        elif demand < 85000: demand_level = 4   # 极高
        else: demand_level = 5                  # 极端
        
        # 2. 离散化一天中的时段 (不变)
        hour = timestamp.hour
        if 0 <= hour < 7: time_slot = 0    # 凌晨
        elif 7 <= hour < 12: time_slot = 1   # 上午
        elif 12 <= hour < 18: time_slot = 2  # 下午
        else: time_slot = 3                   # 晚高峰
        
        return (demand_level, time_slot)

    def choose_action(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_space_size)
        if np.random.random() < self.epsilon:
            return np.random.choice(list(self.actions.keys()))
        else:
            return np.argmax(self.q_table[state])

    def generate_bid(self, action):
        markup = self.actions[action]
        return (self.effective_marginal_cost * (1 + markup), self.capacity)

    def update_q_table(self, state, action, reward, next_state):
        if state not in self.q_table: self.q_table[state] = np.zeros(self.action_space_size)
        if next_state not in self.q_table: self.q_table[next_state] = np.zeros(self.action_space_size)
        
        old_value = self.q_table[state][action]
        next_max = np.max(self.q_table[next_state])
        new_value = old_value + self.lr * (reward + self.gamma * next_max - old_value)
        self.q_table[state][action] = new_value

# --- 2. 市场环境类 (无变动) ---
class MarketEnvironment:
    # ... (代码与之前版本完全相同)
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
LEARNING_RATE_QL = 0.1
DISCOUNT_FACTOR = 0.95
EPSILON_START, EPSILON_END, EPSILON_DECAY = 1.0, 0.01, 0.99995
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

print("Initializing Q-Learning agents...")
agents = [
    QLearningAgent(
        unit_id=row['unit ID'], capacity=row['Capacity（MW）'],
        utilization_hour=row['utilization hour (h)'],
        coal_consumption=row['coal consumption (g coal/KWh)'],
        power_consumption_rate=row['power consumption rate (%)'],
        coal_price=COAL_PRICE,
        learning_rate_ql=LEARNING_RATE_QL, discount_factor=DISCOUNT_FACTOR, epsilon=EPSILON_START
    ) for index, row in unit_df.iterrows()
]
market = MarketEnvironment()

print("Starting training phase with Reward Shaping...")
epsilon = EPSILON_START
for i in tqdm(range(len(train_df)), desc="Training"):
    current_row, next_row = train_df.iloc[i], train_df.iloc[i + 1] if i + 1 < len(train_df) else train_df.iloc[i]
    current_state = agents[0].get_state(current_row['timestamp'], current_row['demand'])
    next_state = agents[0].get_state(next_row['timestamp'], next_row['demand'])
    
    actions_taken = {agent.unit_id: agent.choose_action(current_state) for agent in agents}
    bids = [(agent.unit_id, agent.generate_bid(actions_taken[agent.unit_id])) for agent in agents]
    clearing_price, dispatched_ids = market.clear_market(current_row['demand'], bids)
    dispatched_id_set = set(dispatched_ids)
    
    for agent in agents:
        reward = 0
        if agent.unit_id in dispatched_id_set:
            profit = (clearing_price - agent.effective_marginal_cost) * agent.capacity
            reward = max(profit, 0)
            
            # ##################################################################
            # ###############      【核心改进 1: 奖励塑造】      ###############
            # 如果是Peaker, 并且成功创造了价格尖峰，给予巨额奖金
            if agent.role == 'PEAKER' and clearing_price > 600:
                reward += 50000  # 给予一个巨大的“头彩”奖励
            # ##################################################################
            
        action = actions_taken[agent.unit_id]
        agent.update_q_table(current_state, action, reward, next_state)

    epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
    for agent in agents: agent.epsilon = epsilon
        
print("Training finished.")

with open("q_tables_shaped.pkl", "wb") as f: pickle.dump([agent.q_table for agent in agents], f)
print("Agents' shaped Q-tables have been saved.")

# --- 预测阶段 (无变动) ---
print("Starting prediction phase...")
for agent in agents: agent.epsilon = 0.0
predictions = []
for index, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
    state = agents[0].get_state(row['timestamp'], row['demand'])
    actions = {agent.unit_id: agent.choose_action(state) for agent in agents}
    bids = [(agent.unit_id, agent.generate_bid(actions[agent.unit_id])) for agent in agents]
    predicted_price, _ = market.clear_market(row['demand'], bids)
    predictions.append(predicted_price)

# --- 评估与可视化 (无变动) ---
print("Prediction finished. Evaluating results...")
test_df['predicted_price'] = predictions
actual = test_df['clearing price (CNY/MWh)']
predicted = test_df['predicted_price']
valid_indices = actual > 1
mse = mean_squared_error(actual[valid_indices], predicted[valid_indices])
rmse = np.sqrt(mse)
print(f"\nEvaluation Metrics on Test Set: Root Mean Squared Error (RMSE): {rmse:.2f}")

plt.figure(figsize=(15, 7))
plt.plot(test_df['timestamp'], actual, label='Actual Price', alpha=0.7, linewidth=1.5)
plt.plot(test_df['timestamp'], predicted, label='Predicted Price (Q-Learning w/ Shaping)', alpha=0.8, linestyle='-', linewidth=1.5)
plt.title('Actual vs. Predicted Price with Shaped Q-Learning Agents')
plt.xlabel('Date'), plt.ylabel('Price (CNY/MWh)')
plt.legend(), plt.grid(True), plt.ylim(-50, 1500)
plt.show()
