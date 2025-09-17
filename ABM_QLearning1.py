import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import pickle # 用于保存和加载训练好的Q-tables

# --- 1. [核心重构] 定义基于Q-Learning的智能体 ---
class QLearningAgent:
    def __init__(self, unit_id, capacity, utilization_hour, coal_consumption, 
                 power_consumption_rate, coal_price, learning_rate_ql, discount_factor, epsilon):
        
        self.unit_id = unit_id
        self.capacity = capacity
        
        # RL参数
        self.lr = learning_rate_ql      # Q-Learning的学习率 (alpha)
        self.gamma = discount_factor # 折扣因子 (gamma)
        self.epsilon = epsilon       # 探索率 (epsilon)
        
        # 成本和角色定义 (与之前类似，但现在是Agent内部的知识)
        base_emc = ((coal_consumption * 1000) * coal_price) / (1 - power_consumption_rate)
        if utilization_hour < 2500:
            self.role = 'PEAKER'
            self.effective_marginal_cost = base_emc + 300
        else:
            self.role = 'BASELOAD'
            self.effective_marginal_cost = base_emc

        # ##################################################################
        # ###############        【核心变化：动作空间】        ###############
        # 定义Agent可以采取的离散动作 (即不同的Markup策略)
        # 每个动作对应一个markup百分比
        if self.role == 'PEAKER':
            self.actions = {0: 0.5, 1: 1.0, 2: 1.5, 3: 2.5} # 调峰机组的激进动作
        else:
            self.actions = {0: 0.05, 1: 0.15, 2: 0.25, 3: 0.40} # 基荷机组的保守动作
        self.action_space_size = len(self.actions)
        # ##################################################################

        # ##################################################################
        # ###############        【核心变化：Q-Table】         ###############
        # 初始化Q-Table为一个字典，初始值为0
        # 键是状态(state)，值是每个动作的Q值列表
        self.q_table = {}
        # ##################################################################

    def get_state(self, timestamp, demand):
        """将连续的市场信息离散化为状态"""
        # 1. 离散化需求水平
        if demand < 40000: demand_level = 0 # 极低
        elif demand < 55000: demand_level = 1 # 低
        elif demand < 70000: demand_level = 2 # 中
        else: demand_level = 3 # 高
        
        # 2. 离散化一天中的时段
        hour = timestamp.hour
        if 0 <= hour < 7: time_slot = 0    # 凌晨
        elif 7 <= hour < 12: time_slot = 1   # 上午
        elif 12 <= hour < 18: time_slot = 2  # 下午
        else: time_slot = 3                   # 晚高峰

        # 状态是一个元组，例如 (需求水平=2, 时段=3)
        return (demand_level, time_slot)

    def choose_action(self, state):
        """使用Epsilon-Greedy策略选择动作"""
        # 初始化这个状态的Q值（如果第一次遇到）
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_space_size)

        if np.random.random() < self.epsilon:
            # 探索：随机选择一个动作
            return np.random.choice(list(self.actions.keys()))
        else:
            # 利用：选择当前状态下Q值最高的动作
            return np.argmax(self.q_table[state])

    def generate_bid(self, action):
        """根据选择的动作生成具体报价"""
        markup = self.actions[action]
        bid_price = self.effective_marginal_cost * (1 + markup)
        return (bid_price, self.capacity)

    def update_q_table(self, state, action, reward, next_state):
        """核心的Q-Learning更新规则"""
        # 确保新旧状态都在Q-Table中
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_space_size)
        if next_state not in self.q_table:
            self.q_table[next_state] = np.zeros(self.action_space_size)

        # Q-Learning公式: Q(s,a) = Q(s,a) + alpha * [R + gamma * max(Q(s',a')) - Q(s,a)]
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
# --- Q-Learning 超参数 ---
LEARNING_RATE_QL = 0.1  # Alpha: Q-Learning的学习率
DISCOUNT_FACTOR = 0.95 # Gamma: 对未来奖励的折扣因子
EPSILON_START = 1.0    # 初始探索率
EPSILON_END = 0.01     # 最终探索率
EPSILON_DECAY = 0.99995 # 探索率的衰减率

# --- 其他参数 ---
COAL_PRICE = 0.0011

# --- 数据加载 (无变动) ---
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

# --- 初始化 ---
print("Initializing Q-Learning agents...")
agents = [
    QLearningAgent(
        unit_id=row['unit ID'], capacity=row['Capacity（MW）'],
        utilization_hour=row['utilization hour (h)'],
        coal_consumption=row['coal consumption (g coal/KWh)'],
        power_consumption_rate=row['power consumption rate (%)'],
        coal_price=COAL_PRICE,
        learning_rate_ql=LEARNING_RATE_QL,
        discount_factor=DISCOUNT_FACTOR,
        epsilon=EPSILON_START
    ) for index, row in unit_df.iterrows()
]
peaker_count = sum(1 for agent in agents if agent.role == 'PEAKER')
print(f"Total agents: {len(agents)}. Identified {peaker_count} PEAKER units.")
market = MarketEnvironment()

# --- 训练阶段 ---
print("Starting training phase with Q-Learning...")
epsilon = EPSILON_START
for i in tqdm(range(len(train_df)), desc="Training"):
    current_row = train_df.iloc[i]
    current_timestamp = current_row['timestamp']
    current_demand = current_row['demand']

    # 1. 获取当前状态 & 所有Agent选择动作
    current_state = agents[0].get_state(current_timestamp, current_demand) # 状态对所有agent都一样
    actions_taken = {agent.unit_id: agent.choose_action(current_state) for agent in agents}
    
    # 2. 生成报价并出清市场
    bids_with_ids = [(agent.unit_id, agent.generate_bid(actions_taken[agent.unit_id])) for agent in agents]
    clearing_price, dispatched_ids = market.clear_market(current_demand, bids_with_ids)
    dispatched_id_set = set(dispatched_ids)
    
    # 3. 计算奖励并更新Q-Table
    # 获取下一个状态，用于Q-table更新
    next_timestamp = train_df.iloc[i + 1]['timestamp'] if i + 1 < len(train_df) else current_timestamp
    next_demand = train_df.iloc[i + 1]['demand'] if i + 1 < len(train_df) else current_demand
    next_state = agents[0].get_state(next_timestamp, next_demand)
    
    for agent in agents:
        reward = 0
        if agent.unit_id in dispatched_id_set:
            profit = (clearing_price - agent.effective_marginal_cost) * agent.capacity
            reward = max(profit, 0) # 奖励不能为负
            
        action = actions_taken[agent.unit_id]
        agent.update_q_table(current_state, action, reward, next_state)

    # 4. 衰减Epsilon
    epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
    for agent in agents:
        agent.epsilon = epsilon
        
print("Training finished.")

# [新增] 保存训练好的Q-Tables
with open("q_tables.pkl", "wb") as f:
    pickle.dump([agent.q_table for agent in agents], f)
print("Agents' Q-tables have been saved.")

# --- 预测阶段 ---
print("Starting prediction phase...")
# 在预测时，我们不再探索，只利用学到的最优策略
for agent in agents:
    agent.epsilon = 0.0 

predictions = []
for index, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
    current_timestamp = row['timestamp']
    current_demand = row['demand']
    
    # 1. 获取状态并选择最优动作
    current_state = agents[0].get_state(current_timestamp, current_demand)
    # 注意：如果预测时遇到一个训练时从未见过的状态，Agent会选择第一个动作（Q值为0）
    actions_taken = {agent.unit_id: agent.choose_action(current_state) for agent in agents}
    
    # 2. 生成报价并获得预测价格
    bids_with_ids = [(agent.unit_id, agent.generate_bid(actions_taken[agent.unit_id])) for agent in agents]
    predicted_price, _ = market.clear_market(current_demand, bids_with_ids)
    predictions.append(predicted_price)

# --- 评估与可视化 ---
print("Prediction finished. Evaluating results...")
test_df['predicted_price'] = predictions
actual = test_df['clearing price (CNY/MWh)']
predicted = test_df['predicted_price']

valid_indices = actual > 1
mse = mean_squared_error(actual[valid_indices], predicted[valid_indices])
rmse = np.sqrt(mse)

print(f"\nEvaluation Metrics on Test Set:")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

plt.figure(figsize=(15, 7))
plt.plot(test_df['timestamp'], actual, label='Actual Price', alpha=0.7, linewidth=1.5)
plt.plot(test_df['timestamp'], predicted, label='Predicted Price (Q-Learning)', alpha=0.8, linestyle='-', linewidth=1.5)
plt.title('Actual vs. Predicted Price with Q-Learning Agents')
plt.xlabel('Date')
plt.ylabel('Price (CNY/MWh)')
plt.legend()
plt.grid(True)
plt.ylim(-50, 1500)
plt.show()