# cookgame.py - REAL Cooking Game + Reinforcement Learning
# Run: python cookgame.py

import tkinter as tk
import random

RECIPES = {
    "🍕 Pizza": {"ingredients": ["🍅 Tomato", "🧀 Cheese", "🍞 Dough"], "color": "#FF9800", "time": 15},
    "🍔 Burger": {"ingredients": ["🍞 Bun", "🥩 Patty", "🧀 Cheese"], "color": "#FF5722", "time": 12},
    "🥗 Salad": {"ingredients": ["🥬 Lettuce", "🍅 Tomato", "🥒 Cucumber"], "color": "#4CAF50", "time": 10},
    "🍝 Pasta": {"ingredients": ["🍝 Noodles", "🍅 Tomato", "🧀 Cheese"], "color": "#E91E63", "time": 14},
}

ALL_INGREDIENTS = ["🍅 Tomato", "🧀 Cheese", "🍞 Dough", "🍞 Bun", "🥩 Patty", "🥬 Lettuce", "🥒 Cucumber", "🍝 Noodles", "🌶️ Chilli", "🧅 Onion"]

class CookingGame:
    def __init__(self, root):
        self.root = root
        self.root.title("🍳 Cooking Game - Learn by Reward & Penalty")
        self.root.configure(bg="#FFF3E0")
        self.root.resizable(False, False)

        self.score = 0
        self.level = 1
        self.episode = 1
        self.cooking = False
        self.time_left = 0
        self.current_order = None
        self.pan = []
        self.q_table = {}  # RL: learns which ingredient is good

        # --- TOP BAR ---
        top = tk.Frame(root, bg="#FF7043", height=70)
        top.pack(fill="x")
        tk.Label(top, text="🍳 MASTER CHEF", font=("Arial", 18, "bold"), bg="#FF7043", fg="white").pack(side="left", padx=10)
        self.score_label = tk.Label(top, text="Score: 0  ⭐", font=("Arial", 14, "bold"), bg="#FF7043", fg="yellow")
        self.score_label.pack(side="right", padx=10)
        self.level_label = tk.Label(top, text="Level: 1  |  Episode: 1", font=("Arial", 12, "bold"), bg="#FF7043", fg="white")
        self.level_label.pack(side="right")

        # --- ORDER BOARD ---
        order_frame = tk.Frame(root, bg="#FFE0B2", bd=3, relief="ridge")
        order_frame.pack(fill="x", padx=10, pady=10)
        tk.Label(order_frame, text="🧑‍🍳 CUSTOMER ORDER:", font=("Arial", 12, "bold"), bg="#FFE0B2").pack(side="left", padx=5)
        self.order_label = tk.Label(order_frame, text="", font=("Arial", 16, "bold"), bg="#FFE0B2", fg="#D32F2F")
        self.order_label.pack(side="left", padx=5)
        self.timer_label = tk.Label(order_frame, text="⏰ --", font=("Arial", 14, "bold"), bg="#FFE0B2", fg="red")
        self.timer_label.pack(side="right", padx=10)

        # --- PAN / COOKING AREA ---
        pan_frame = tk.Frame(root, bg="#FFF3E0")
        pan_frame.pack(pady=5)
        tk.Label(pan_frame, text="🍳 YOUR PAN", font=("Arial", 13, "bold"), bg="#FFF3E0").pack()
        self.pan_label = tk.Label(pan_frame, text="Pan is empty...", font=("Arial", 20), bg="#FFECB3", width=35, height=2, relief="sunken", bd=3)
        self.pan_label.pack(pady=5)
        self.feedback_label = tk.Label(pan_frame, text="Click ingredients below to cook!", font=("Arial", 12, "bold"), bg="#FFF3E0", fg="#1565C0")
        self.feedback_label.pack()

        # --- INGREDIENT BUTTONS - COLORFUL ---
        tk.Label(root, text="🥦 CHOOSE INGREDIENTS:", font=("Arial", 12, "bold"), bg="#FFF3E0").pack()
        ing_frame = tk.Frame(root, bg="#FFF3E0")
        ing_frame.pack(padx=10, pady=5)

        colors = ["#FFCDD2","#FFE0B2","#FFF9C4","#C8E6C9","#BBDEFB","#E1BEE7","#B2DFDB","#FFCCBC","#F0F4C3","#D7CCC8"]
        for i, ing in enumerate(ALL_INGREDIENTS):
            b = tk.Button(ing_frame, text=ing, font=("Arial", 11, "bold"), bg=colors[i%len(colors)], width=12, height=2,
                          command=lambda x=ing: self.add_ingredient(x))
            b.grid(row=i//5, column=i%5, padx=4, pady=4)

        # --- ACTION BUTTONS ---
        act = tk.Frame(root, bg="#FFF3E0")
        act.pack(pady=10)
        tk.Button(act, text="🔥 COOK", command=self.cook, bg="#FF5722", fg="white", font=("Arial", 13, "bold"), width=12, height=2).pack(side="left", padx=5)
        tk.Button(act, text="🍽️ SERVE", command=self.serve, bg="#4CAF50", fg="white", font=("Arial", 13, "bold"), width=12, height=2).pack(side="left", padx=5)
        tk.Button(act, text="🗑️ CLEAR PAN", command=self.clear_pan, bg="#9E9E9E", fg="white", font=("Arial", 13, "bold"), width=12, height=2).pack(side="left", padx=5)
        tk.Button(act, text="🤖 AI CHEF TIP", command=self.ai_tip, bg="#2196F3", fg="white", font=("Arial", 13, "bold"), width=14, height=2).pack(side="left", padx=5)

        # --- REWARD LOG ---
        tk.Label(root, text="📜 Reward / Penalty Log (Reinforcement Learning):", font=("Arial", 11, "bold"), bg="#FFF3E0").pack()
        self.log = tk.Listbox(root, width=70, height=5, font=("Arial", 10), bg="#FFFDE7")
        self.log.pack(padx=10, pady=5)

        self.new_order()

    def log_msg(self, msg):
        self.log.insert(0, msg)
        if self.log.size() > 8:
            self.log.delete(8, tk.END)

    def new_order(self):
        self.current_order = random.choice(list(RECIPES.keys()))
        recipe = RECIPES[self.current_order]
        self.time_left = recipe["time"]
        self.pan = []
        self.cooking = False
        self.order_label.config(text=f"{self.current_order}  →  Need: {' + '.join(recipe['ingredients'])}", fg=recipe["color"])
        self.pan_label.config(text="Pan is empty...")
        self.feedback_label.config(text="Click ingredients to cook!", fg="#1565C0")
        self.update_timer()

    def update_timer(self):
        self.timer_label.config(text=f"⏰ {self.time_left}s")
        if self.time_left > 0:
            self.time_left -= 1
            # Burnt if time over and not served
            if self.time_left == 0 and self.cooking:
                self.score -= 15
                self.log_msg(f"🔥 BURNT! -15 Penalty | Order failed")
                self.feedback_label.config(text="🔥 BURNT! -15 Penalty! New Order...", fg="red")
                self.update_score()
                self.root.after(1500, self.next_episode)
                return
            self.root.after(1000, self.update_timer)
        elif not self.cooking:
            # Time out without cooking
            self.score -= 10
            self.log_msg(f"⏰ Too Slow! -10 Penalty | Customer left")
            self.feedback_label.config(text="⏰ Too Slow! -10 Penalty!", fg="red")
            self.update_score()
            self.root.after(1500, self.next_episode)

    def add_ingredient(self, ing):
        if len(self.pan) >= 3:
            self.feedback_label.config(text="Pan full! Click SERVE or CLEAR", fg="red")
            return
        self.pan.append(ing)
        self.pan_label.config(text=" + ".join(self.pan))
        # RL Feedback instantly: is this ingredient correct?
        needed = RECIPES[self.current_order]["ingredients"]
        if ing in needed and self.pan.count(ing) <= needed.count(ing):
            self.feedback_label.config(text=f"✅ Good! {ing} is correct! +2", fg="green")
            self.score += 2
            # RL: Learn Q value increases
            self.q_table[ing] = self.q_table.get(ing, 0) + 2
        else:
            self.feedback_label.config(text=f"❌ Wrong! {ing} not needed! -5", fg="red")
            self.score -= 5
            self.log_msg(f"❌ Wrong Ingredient {ing} : -5 Penalty")
            self.q_table[ing] = self.q_table.get(ing, 0) - 5
        self.update_score()

    def cook(self):
        if not self.pan:
            self.feedback_label.config(text="Pan empty! Add ingredients first!", fg="red")
            return
        self.cooking = True
        self.pan_label.config(text="🔥 Cooking... " + " + ".join(self.pan))
        self.feedback_label.config(text="🔥 Cooking... Click SERVE when ready!", fg="#FF5722")

    def serve(self):
        if not self.pan:
            self.feedback_label.config(text="Nothing to serve!", fg="red")
            return
        needed = RECIPES[self.current_order]["ingredients"]
        # Check if pan matches recipe (order doesn't matter)
        if sorted(self.pan) == sorted(needed):
            reward = 20 + self.time_left  # faster = more reward
            self.score += reward
            self.log_msg(f"🎉 Correct {self.current_order} Served! +{reward} REWARD")
            self.feedback_label.config(text=f"🎉 Perfect! +{reward} REWARD! Customer Happy 😊", fg="green")
            self.level += 1
        else:
            self.score -= 10
            self.log_msg(f"🤢 Wrong Dish! Needed {needed} Got {self.pan} : -10 Penalty")
            self.feedback_label.config(text=f"🤢 Wrong Dish! -10 Penalty! Needed: {needed}", fg="red")
        self.update_score()
        self.root.after(1800, self.next_episode)

    def clear_pan(self):
        self.pan = []
        self.pan_label.config(text="Pan is empty...")
        self.feedback_label.config(text="Pan cleared!", fg="black")

    def next_episode(self):
        self.episode += 1
        self.new_order()

    def update_score(self):
        self.score_label.config(text=f"Score: {self.score}  ⭐")
        self.level_label.config(text=f"Level: {self.level}  |  Episode: {self.episode}")

    def ai_tip(self):
        # RL Agent suggests best ingredient based on learned Q-values
        needed = RECIPES[self.current_order]["ingredients"]
        remaining = [x for x in needed if x not in self.pan]
        if not remaining:
            self.feedback_label.config(text="🤖 AI: Pan is ready! Click SERVE!", fg="#2196F3")
            return
        # AI learns: pick ingredient with highest Q, else first needed
        best = max(remaining, key=lambda x: self.q_table.get(x, 0))
        self.feedback_label.config(text=f"🤖 AI Chef (Q-Learning) suggests: {best}  | Learned Q: {self.q_table}", fg="#2196F3")

if __name__ == "__main__":
    root = tk.Tk()
    game = CookingGame(root)
    root.mainloop()