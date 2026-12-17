"""入口：``python -m src.train``"""
from src.train.trainer import apply_threading_patch, main

# 在导入重型库后尽早应用线程兼容补丁
apply_threading_patch()

if __name__ == "__main__":
    main()
