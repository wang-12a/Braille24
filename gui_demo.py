"""课堂演示和自动检查共用的入口。"""
# 真实窗口在 projector.py。这里沿用原入口，也让检查脚本能从 gui_demo 导入窗口类和本地图标记。
from projector import BrailleDemoApp, CUSTOM_DEMO_PLACEHOLDER, main

# 运行 `python gui_demo.py` 时调用 main()。如果是检查脚本导入，不会自动打开窗口。
if __name__ == "__main__":
    main()
