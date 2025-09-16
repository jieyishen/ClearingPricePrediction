import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec

# --- 1. 定义主体（发电机组）类 (代码不变) ---
class GeneratorAgent:
    def __init__(self, unit_id, capacity, coal_consumption, power_consumption_rate, coal_price, learning_rate):
        self.unit_id = unit_id
        self.capacity = capacity
        self.coal_consumption_per_mwh = coal_consumption * 1000
        self.power_consumption_rate = power_consumption_rate
        self.coal_price = coal_price
        self.learning_rate = learning_rate
        self.effective_marginal_cost = (self.coal_consumption_per_mwh * self.coal_price) / (1 - self.power_consumption_rate)
        self.markup = np.random.uniform(0.01, 0.1)

    def generate_bid(self):
        bid_price = self.effective_marginal_cost * (1 + self.markup)
        return (bid_price, self.capacity)

    def update_strategy(self, was_dispatched):
        if was_dispatched:
            self.markup *= (1 + self.learning_rate)
        else:
            self.markup *= (1 - self.learning_rate)
        self.markup = np.clip(self.markup, 0.0, 0.5)

# --- 2. 定义市场环境类 (代码不变) ---
class MarketEnvironment:
    def clear_market(self, demand, bids_with_ids):
        if demand <= 0:
            return 0, []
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
        if cumulative_capacity < demand and sorted_bids:
            clearing_price = sorted_bids[-1][1][0]
        return clearing_price, dispatched_agents_ids

# --- 3. [新增] 可视化类 ---
class SimulationVisualizer:
    def __init__(self, agents, train_df, price_max=1500, demand_max=100000):
        self.agents = agents
        self.train_df = train_df
        
        self.fig = plt.figure(figsize=(16, 9), constrained_layout=True)
        gs = GridSpec(2, 2, figure=self.fig)
        self.ax1 = self.fig.add_subplot(gs[0, 0])
        self.ax2 = self.fig.add_subplot(gs[0, 1])
        self.ax3 = self.fig.add_subplot(gs[1, :])

        # Subplot 1: Supply Curve
        self.ax1.set_title("Market Supply Curve & Clearing")
        self.ax1.set_xlabel("Cumulative Capacity (MW)")
        self.ax1.set_ylabel("Bid Price (CNY/MWh)")
        self.ax1.set_ylim(0, price_max)

        # Subplot 2: Markup Distribution
        self.ax2.set_title("Agents' Markup Distribution")
        self.ax2.set_xlabel("Markup Value")
        self.ax2.set_ylabel("Frequency")
        self.ax2.set_xlim(0, 0.5)

        # Subplot 3: Price Time Series
        self.ax3.set_title("Simulated vs. Actual Price")
        self.ax3.set_xlabel("Time Step")
        self.ax3.set_ylabel("Price (CNY/MWh)")
        self.ax3.set_ylim(0, price_max)
        self.time_steps = []
        self.sim_prices = []
        self.actual_prices = []
        self.sim_line, = self.ax3.plot([], [], lw=2, label='Simulated Price')
        self.actual_line, = self.ax3.plot([], [], lw=2, alpha=0.7, label='Actual Price')
        self.ax3.legend()
        self.ax3.grid(True)

    def update(self, frame_data):
        i, bids, demand, sim_price, actual_price, dispatched_ids = frame_data
        
        # --- Update Subplot 1: Supply Curve ---
        self.ax1.cla()
        self.ax1.set_title(f"Market Clearing at Step {i} ({self.train_df['Day/Time'].iloc[i].strftime('%Y-%m-%d %H:%M')})")
        self.ax1.set_xlabel("Cumulative Capacity (MW)")
        self.ax1.set_ylabel("Bid Price (CNY/MWh)")
        
        sorted_bids = sorted(bids, key=lambda x: x[0])
        prices = [b[0] for b in sorted_bids]
        capacities = [b[1] for b in sorted_bids]
        cum_caps = np.cumsum(capacities)
        
        self.ax1.step(cum_caps, prices, where='pre', label='Supply Curve')
        self.ax1.axvline(demand, color='r', linestyle='--', label=f'Demand: {demand:.0f} MW')
        self.ax1.axhline(sim_price, color='g', linestyle='--', label=f'Clearing Price: {sim_price:.2f} CNY/MWh')
        self.ax1.legend()
        self.ax1.set_ylim(0, 1500) # Reset ylim after cla()
        self.ax1.grid(True)
        
        # --- Update Subplot 2: Markup Distribution ---
        self.ax2.cla()
        self.ax2.set_title("Agents' Markup Distribution")
        self.ax2.set_xlabel("Markup Value")
        markups = [agent.markup for agent in self.agents]
        self.ax2.hist(markups, bins=30, range=(0, 0.5), color='skyblue', edgecolor='black')
        self.ax2.set_xlim(0, 0.5) # Reset xlim after cla()
        
        # --- Update Subplot 3: Price Time Series ---
        self.time_steps.append(i)
        self.sim_prices.append(sim_price)
        self.actual_prices.append(actual_price)
        
        # Only keep the last N points for better visualization
        N = 200 
        self.sim_line.set_data(self.time_steps[-N:], self.sim_prices[-N:])
        self.actual_line.set_data(self.time_steps[-N:], self.actual_prices[-N:])
        self.ax3.relim()
        self.ax3.autoscale_view()
        self.ax3.set_ylim(0, 1500)
        self.ax3.grid(True)
        
        return self.sim_line, self.actual_line

# --- 4. 主仿真流程 (修改后) ---
if __name__ == '__main__':
    # --- 参数设置 ---
    COAL_PRICE = 0.12  # 元/g，即 1200 元/吨
    LEARNING_RATE = 0.005 # Agent学习率
    VISUALIZE_TRAINING = True # <-- 设置为True以开启可视化, False则快速运行
    VISUALIZATION_STEPS = 500 # 可视化多少个训练步骤

    # --- 数据加载 ---
    print("Loading data...")
    base_path=Path("data")
    price_df = pd.read_csv(base_path / 'electricity_price_parsed.csv')
    unit_df = pd.read_csv(base_path / 'unit.csv')
    price_df['timestamp'] = pd.to_datetime(price_df['timestamp'])
    train_df = price_df[price_df['timestamp'] < '2023-07-01']
    test_df = price_df[price_df['timestamp'] >= '2023-07-01']

    # --- 初始化 ---
    print("Initializing agents and market...")
    agents = [
        GeneratorAgent(
            unit_id=row['unit ID'],
            capacity=row['Capacity（MW）'],
            coal_consumption=row['coal consumption (g coal/KWh)'],
            power_consumption_rate=row['power consumption rate (%)'],
            coal_price=COAL_PRICE,
            learning_rate=LEARNING_RATE
        ) for _, row in unit_df.iterrows()
    ]
    market = MarketEnvironment()

    # --- 训练阶段 ---
    if VISUALIZE_TRAINING:
        print(f"Starting training with REAL-TIME VISUALIZATION for {VISUALIZATION_STEPS} steps...")
        visualizer = SimulationVisualizer(agents, train_df)

        def training_step_generator():
            for i, row in train_df.head(VISUALIZATION_STEPS).iterrows():
                current_demand = row['demand']
                actual_price = row['clearing price (CNY/MWh)']
                
                bids_with_ids = [(agent.unit_id, agent.generate_bid()) for agent in agents]
                bids = [b[1] for b in bids_with_ids]
                
                sim_price, dispatched_ids = market.clear_market(current_demand, bids_with_ids)
                
                dispatched_id_set = set(dispatched_ids)
                for agent in agents:
                    was_dispatched = agent.unit_id in dispatched_id_set
                    agent.update_strategy(was_dispatched)
                
                yield i, bids, current_demand, sim_price, actual_price, dispatched_ids

        ani = animation.FuncAnimation(visualizer.fig, visualizer.update, 
                                      frames=training_step_generator, 
                                      interval=50, blit=False, save_count=VISUALIZATION_STEPS)
        plt.show()

        # 注意：可视化结束后，模型只训练了 VISUALIZATION_STEPS 步。
        # 如果需要继续完整训练以获得最佳预测效果，需要在这里添加一个完整的训练循环
        print("Visualization finished. For full prediction accuracy, run with VISUALIZE_TRAINING=False.")
        # 为了演示，我们在这里继续训练剩余的部分
        print("Continuing training for the remaining steps...")
        remaining_train_df = train_df.iloc[VISUALIZATION_STEPS:]
        for index, row in tqdm(remaining_train_df.iterrows(), total=len(remaining_train_df), desc="Continuing Training"):
            # ... (此处省略与非可视化模式下相同的训练代码) ...
            current_demand = row['demand']
            bids_with_ids = [(agent.unit_id, agent.generate_bid()) for agent in agents]
            _, dispatched_ids = market.clear_market(current_demand, bids_with_ids)
            dispatched_id_set = set(dispatched_ids)
            for agent in agents:
                agent.update_strategy(agent.unit_id in dispatched_id_set)

    else: # 非可视化模式，快速运行
        print("Starting training phase (non-visual mode)...")
        for index, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Training"):
            current_demand = row['demand']
            bids_with_ids = [(agent.unit_id, agent.generate_bid()) for agent in agents]
            _, dispatched_ids = market.clear_market(current_demand, bids_with_ids)
            dispatched_id_set = set(dispatched_ids)
            for agent in agents:
                agent.update_strategy(agent.unit_id in dispatched_id_set)

    print("Training finished.")

    # --- 预测和评估阶段 (代码不变) ---
    print("Starting prediction phase...")
    predictions = []
    for index, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
        current_demand = row['demand']
        bids_with_ids = [(agent.unit_id, agent.generate_bid()) for agent in agents]
        predicted_price, _ = market.clear_market(current_demand, bids_with_ids)
        predictions.append(predicted_price)
        
    print("Prediction finished. Evaluating results...")
    test_df['predicted_price'] = predictions
    actual = test_df['clearing price (CNY/MWh)']
    predicted = test_df['predicted_price']
    
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted)**2))
    
    print(f"\nEvaluation Metrics on Test Set:")
    print(f"MAE: {mae:.2f} CNY/MWh")
    print(f"RMSE: {rmse:.2f} CNY/MWh")

    # 最终结果的可视化
    plt.figure(figsize=(15, 7))
    plt.plot(test_df['timestamp'], test_df['clearing price (CNY/MWh)'], label='Actual Price', alpha=0.8)
    plt.plot(test_df['timestamp'], test_df['predicted_price'], label='Predicted Price (ABM)', alpha=0.8)
    plt.title('Final Result: Actual vs. Predicted Clearing Price on Test Set')
    plt.xlabel('Date')
    plt.ylabel('Price (CNY/MWh)')
    plt.legend()
    plt.grid(True)
    plt.show()