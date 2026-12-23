"""Import coarm7_isaac_lab.tasks to register Gymnasium IDs. No Kit import here."""
if __name__ == "coarm7_isaac_lab.tasks":
    from ..registry import register_tasks

    register_tasks()
