TASKS = ("clicks", "carts", "orders")
TASK_TO_ID = {task: idx for idx, task in enumerate(TASKS)}
ID_TO_TASK = {idx: task for task, idx in TASK_TO_ID.items()}

TASK_WEIGHTS = {
    "clicks": 0.10,
    "carts": 0.30,
    "orders": 0.60,
}
