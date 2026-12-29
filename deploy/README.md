# 橘中识局发布与回退

发布目标为 `cchlink.liujh168.com`。沿用博客主机已有的 OpenSSH 主机密钥记录、Nginx、Certbot 账户和 `/var/www/certbot` 验证目录。发布用户需能通过 `root@www.liujh168.com` 的非交互认证。检查域名解析及 80、443 端口，确认没有同名站点或其他人正在调整 Nginx。

## 发布站点

先完成模型与示例图授权核对、构建和本地验收。以下命令从项目根目录运行，第一条只核对本地构建和打包结果。

```powershell
python.exe -B deploy/publish.py
python.exe -B deploy/publish.py --publish
```

脚本会提取 `dist/sw.js` 的资源清单，拒绝不匹配的构建。它将静态文件、部署配置和校验清单上传到主机私有的 `/var/www/cchlink/setup/<版本号>`，校验成功后将静态文件放在 `/var/www/cchlink/releases/<版本号>`。版本号以运行时打印的值为准。每个版本都包含完整的识别包，发布前检查磁盘余量。

首次部署使用现有账户通过 HTTP 验证申请单独的 TLS 证书。站点由 `/etc/nginx/sites-available/cchlink-pwa` 提供，根目录的 `current` 符号链接原子切换。每次重载前先运行 `nginx -t`。服务器会通过本机 HTTPS 比对首页和 `sw.js`，检查失败自动回退。连接中断时先核对 `current`、证书、配置和发布目录内的 `live` 标记，再判断是否需要操作。

公网验收时核对证书、首页、安装清单、图标、Worker、模型与 WASM。用示例图片走一遍识别、手动修改、红黑行棋方、复制布局及两个导入入口。断网重开检查识别包和手动摆子，检查网络请求中没有原图。已安装的旧版可能需要关闭全部应用窗口再打开才能启用新版本。

## 更新博客介绍页

使用已安装 `requests`、`python-dotenv` 的本机 Python。沿用同级 `WpAutoPub/.env` 的授权，也可以用 `CCHLINK_WP_ENV` 指定已有配置文件路径。不要将该文件放进项目。首条命令只读预览。对于本地存档可改用 `--source 文件路径`，无需联网。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python.exe -B deploy/blog.py
python.exe -B deploy/blog.py --publish
```

脚本只更新[潇湘棋士介绍页](https://www.liujh168.com/index.php/cavalier/)的正文，保留现有菜单、链接和其他内容。更新前比对线上识别站首页和 Worker，备份页面到 `output/blog-backup/`，再读取最新内容检查是否被编辑。提交后核对保存结果。遇到连接中断或内容不一致时先再次只读预览，核对线上页面和备份。最后在手机、桌面复查按钮换行、三个链接和导航。

## 回退

若首次上线后决定下线，先撤回博客入口，再撤回应用。若只是恢复上一个应用版本且入口仍有效，保留博客入口。以下参数应替换为实际备份路径与发布时打印的版本号。

```powershell
python.exe -B deploy/blog.py --restore <更新前备份路径>
python.exe -B deploy/publish.py --rollback <当前版本号>
```

博客回退只在新正文恰好等于对备份应用本次变更时才执行。站点回退只接受仍在使用且配置未被另行修改的版本，恢复上一版链接与站点配置。首次部署回退将停用该站点并保留已签发的证书与发布记录。已缓存的离线应用仍可能在用户设备上运行，撤回入口无法清除此类副本。
