# 开发与验证

使用 Node.js 22 或更高版本。无需安装第三方包。在项目根目录执行以下命令。

```sh
node test.mjs
node build.mjs
node scripts/check-build.mjs
```

使用 npm 时可以直接运行 `npm run check`。构建产物为 `dist/index.html`。修改 UI 后，请在浏览器中核对训练、推理、强化学习、模型对比、参数帮助与 Excel 导出。

## 修改计算公式

1. 在变更说明中给出公式、单位、假设、数据类型和张量生存期。区分逻辑元素与实际布局、视图与独立分配。
2. 在 `test.mjs` 增加可独立复算的小例子和一个边界用例，检查单卡与分片总量、并行约束、阶段复用及重复计数。
3. 同步更新 `help.js`、`reports.js` 和相关文档。仅提交通用示例，避免上传实测日志、内网地址、令牌或原始模型文件。

## 可选的模型快照刷新

常规构建直接读取版本库中的 `weights.js`。刷新需 Python 3、curl 和网络。以下命令在临时目录下载公开索引与分片头，并生成候选文件，保留原快照。

```sh
project="$PWD"
scratch="$(mktemp -d)"
(
  cd "$scratch" || exit 1
  python3 "$project/scripts/headers.py" &&
  python3 "$project/scripts/aggregate.py" "$scratch/headers" &&
  python3 "$project/scripts/wraps.py" "$scratch/headers/0" > hybrid-wraps.txt
)
echo "$scratch"
```

先检查分片是否齐全、分类和参数形状是否变化，再复核生成的 `weights.js` 和 `tensors.js` 中的混合模型包裹表。添加架构还需更新模型注册、注意力与缓存路径、默认拓扑及测试。仅修改总参数量不足以支持新模型。

## 浏览器回归

可选安装 Playwright（或 `playwright-core`）后运行 `node scripts/check-selects.cjs`。默认使用 Chromium，设置 `BROWSER=webkit` 可测试 WebKit。传入已部署的网址可复测线上版本。测试覆盖四个模型、训练和推理子页、RL 后端与布局切换，模拟原生菜单事件检查：`change`/`input` 回调同步执行期间 `#inputs` 内 DOM 零变动，切换前后 `#pick` 及其 `<option>` 节点引用不变。

Safari / WebKit 约束：原生下拉弹出菜单在 `input`/`change` 回调期间仍持有 `<select>` 与 `<option>` 引用。严禁在 `<select>` 的 `input`/`change` 同步处理中删除、替换或移动下拉框（包括用 `innerHTML` 重建其父级容器）；表单重绘必须经 `scheduleView` 推迟到原生回调退出后执行。`#pick` 所在的 `#model-section` 在模型切换时永久驻留。Safari 原生弹出菜单还需在 macOS Safari 上手动选择验证。
