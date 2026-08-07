# 仓库维护与上传说明（维护者）

公开仓库地址：`https://github.com/l2339783088/GAMT-GINE`

本文件仅用于维护发布版本，不参与模型运行。当前发布包已经包含README、MIT
许可证、依赖版本、复现文档、split文件、公开权重、结果文件和完整性检查脚本。

## 推荐上传方式

由于仓库包含多个模型权重文件，推荐使用GitHub Desktop或Git命令行更新仓库，
不要逐个文件在网页中手工上传。

上传前在仓库根目录运行：

```powershell
python verify_release.py
```

若输出以`Release verification completed successfully.`结束，再进行提交。

## GitHub Desktop

1. 打开GitHub Desktop并登录。
2. 选择`File -> Add local repository`并选择当前`GAMT-GINE`目录。
3. 检查变更列表，确认没有`dataset/`原始PDBbind/CASF数据、缓存、密码、令牌或本地绝对路径。
4. 提交信息可使用`Improve reproducibility documentation for revision`。
5. 点击`Push origin`同步到公开仓库。

## 若安装Git命令行

```powershell
git status
git add .
git commit -m "Improve reproducibility documentation for revision"
git push origin main
```

上传完成后再次从GitHub下载ZIP并运行：

```powershell
python verify_release.py
```

以确认公开版本与本地准备的发布包一致。
