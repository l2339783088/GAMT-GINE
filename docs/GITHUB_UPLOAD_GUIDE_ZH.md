# 使用GitHub Desktop发布仓库

本仓库文件较多，使用GitHub Desktop比网页逐个上传更稳妥。

1. 安装并登录GitHub Desktop。
2. 解压`GAMT-GINE_GitHub_release_candidate.zip`。
3. 在GitHub Desktop中选择`File` → `Add local repository`。
4. 选择解压后的`GAMT-GINE_GitHub_release`目录。
5. 如果提示该目录尚不是Git仓库，选择创建仓库：
   - Name：`GAMT-GINE`
   - Description：`Geometry-aware multi-task GINE for protein-ligand binding affinity prediction`
   - 不要勾选自动添加README、.gitignore或license，因为目录中已经有这些文件。
6. 在左下角填写提交信息：`Initial reproducibility release`，然后点击`Commit to main`。
7. 点击`Publish repository`。
8. 取消`Keep this code private`，确认发布为公开仓库。
9. 发布完成后复制仓库网址，将其替换到：
   - `docs/AVAILABILITY_STATEMENTS.md`
   - `docs/REVIEWER_RESPONSE_TEMPLATE.md`
   - 论文的Code Availability和Data Availability部分。

发布前不要把PDBbind原始PDB/SDF文件、API缓存、令牌、密码或本地绝对路径加入仓库。
