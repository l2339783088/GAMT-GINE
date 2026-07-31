# GAMT-GINE GitHub发布包使用说明

本目录已经按照代码原有的相对路径整理，避免为了美观移动脚本后导致
`from model import ...`或数据路径失效。

## 发布前必须完成的两件事

1. 打开`docs/AVAILABILITY_STATEMENTS.md`，把`<GITHUB_REPOSITORY_URL>`替换为
   最终GitHub仓库地址。
2. 决定是否采用MIT许可证。若采用，请修改`LICENSE_TEMPLATE_MIT.txt`中的
   版权所有者，并将文件重命名为`LICENSE`。

## 先进行本地检查

```powershell
Set-Location "解压后的GAMT-GINE_GitHub_release目录"
python .\verify_release.py
```

## 原始数据

仓库不包含PDBbind/CASF原始PDB和SDF文件。用户需要自行获取数据，并按照
`docs/DATA_LAYOUT.md`放置。仓库中的PDB ID划分、模型权重、预测结果和运行效率
结果可以公开。

## GitHub上传方式

该仓库包含40个模型权重和较多文件，不建议逐个通过网页上传。建议使用
GitHub Desktop或Git命令行推送整个解压目录。具体步骤见
`docs/GITHUB_UPLOAD_GUIDE_ZH.md`。
