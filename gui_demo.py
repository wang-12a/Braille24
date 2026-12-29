"""课堂演示和自动检查共用的入口。"""
# 从投影模块导入实际界面类、标记自选图的文字和程序入口；此文件只做启动转接。
from projector import BrailleDemoApp, CUSTOM_DEMO_PLACEHOLDER, main

# 直接运行本文件才启动主程序；其他模块导入时不打开窗口。
if __name__ == "__main__":
    main()
