# Third-Party Notices — campus-club-evaluation

本仓库的原创代码与合成数据采用 MIT License（见 `LICENSE`）。下列第三方 Python 包不是本项目原创作品，也不受本项目 MIT 许可重新授权；它们由使用者在安装时通过 pip 从 PyPI 获取，各自遵循其上游许可证。本仓库不内嵌这些包的源码或二进制文件。

`requirements.txt` 只设置版本下限。下表列出本次验证环境（Python 3.12.14，2026-12-30）实际安装的版本及 `importlib.metadata` 中记录的许可证标识；未来安装的版本、间接依赖和二进制组件可能不同，请以安装后的 `*.dist-info/METADATA`、上游仓库 LICENSE 文件及分发方要求为准。若重新分发完整的虚拟环境/二进制包，应随附相应许可证与版权声明。

## 直接依赖（`requirements.txt`）

| 包 | 本次验证版本 | 许可证（实测元数据） | 上游项目 / 许可信息 |
| --- | --- | --- | --- |
| numpy | 2.6.0 | BSD-3-Clause AND 0BSD AND MIT AND CC0-1.0（打包内含若干第三方组件，以发行包 LICENSE 为准） | https://github.com/numpy/numpy |
| pandas | 3.1.2 | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| scikit-learn | 1.10.0 | BSD-3-Clause | https://github.com/scikit-learn/scikit-learn |
| statsmodels | 0.15.0 | BSD-3-Clause | https://github.com/statsmodels/statsmodels |
| scipy（statsmodels/scikit-learn 依赖，也是本模块实际使用的传递依赖） | 1.18.1 | BSD-3-Clause（发行包另含 OpenBLAS/LAPACK/GCC runtime 等组件声明，以发行包 LICENSE 为准） | https://github.com/scipy/scipy |
| requests | 2.34.2 | Apache-2.0 | https://github.com/psf/requests |
| fastapi | 0.170.5 | MIT | https://github.com/fastapi/fastapi |
| uvicorn | 0.58.0 | BSD-3-Clause | https://github.com/encode/uvicorn |

## 本次验证环境中的主要传递依赖

| 包 | 本次验证版本 | 许可证（实测元数据） | 上游项目 |
| --- | --- | --- | --- |
| starlette | 1.11.2 | BSD-3-Clause | https://github.com/encode/starlette |
| pydantic / pydantic-core | 2.14.4 / 2.50.5 | MIT | https://github.com/pydantic/pydantic |
| annotated-types | 0.9.0 | MIT | https://github.com/annotated-types/annotated-types |
| annotated-doc | 0.0.7 | MIT | https://github.com/fastapi/annotated-doc |
| typing-inspection | 0.4.5 | MIT | https://github.com/pydantic/typing-inspection |
| typing_extensions | 4.16.0 | PSF-2.0 | https://github.com/python/typing_extensions |
| anyio | 4.17.0 | MIT | https://github.com/agronholm/anyio |
| h11 | 0.16.0 | MIT | https://github.com/python-hyper/h11 |
| click | 8.5.1 | BSD-3-Clause | https://github.com/pallets/click |
| idna | 3.22 | BSD-3-Clause | https://github.com/kjd/idna |
| urllib3 | 2.8.1 | MIT | https://github.com/urllib3/urllib3 |
| charset-normalizer | 3.5.3 | MIT | https://github.com/jawah/charset_normalizer |
| certifi | 2026.11.20 | MPL-2.0 | https://github.com/certifi/python-certifi |
| python-dateutil | 4.0.0 | BSD-3-Clause | https://github.com/dateutil/dateutil |
| tzdata | 2026.6 | Apache-2.0 | https://github.com/python/tzdata |
| joblib | 1.6.0 | BSD-3-Clause | https://github.com/joblib/joblib |
| threadpoolctl | 3.8.0 | BSD-3-Clause | https://github.com/joblib/threadpoolctl |
| cloudpickle | 3.1.3 | BSD-3-Clause | https://github.com/cloudpipe/cloudpickle |
| patsy | 1.0.3 | BSD-2-Clause（元数据标注 2-clause BSD） | https://github.com/pydata/patsy |
| formulaic | 1.2.2 | MIT | https://github.com/matthewwardrop/formulaic |
| interface_meta | 2.0.1 | MIT | https://github.com/matthewwardrop/interface_meta |
| wrapt | 2.5.2 | BSD-2-Clause | https://github.com/GrahamDumpleton/wrapt |
| narwhals | 2.31.0 | MIT | https://github.com/narwhals-dev/narwhals |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| opentelemetry-api | 1.46.2 | Apache-2.0 | https://github.com/open-telemetry/opentelemetry-python |

构建/验证工具 `pip`（本次 25.0.1，MIT）与用户自行选择的虚拟环境工具不随本仓库分发；上表未列出的系统或构建环境组件不属于本仓库内容。

## 主要许可证全文入口

- MIT：https://opensource.org/license/mit
- Apache License 2.0：https://www.apache.org/licenses/LICENSE-2.0
- BSD-3-Clause：https://opensource.org/license/bsd-3-clause
- BSD-2-Clause：https://opensource.org/license/bsd-2-clause
- MPL-2.0：https://www.mozilla.org/MPL/2.0/
- PSF-2.0：https://docs.python.org/3/license.html
- 0BSD / CC0-1.0（NumPy 元数据声明中的部分）：https://opensource.org/license/0bsd 、https://creativecommons.org/publicdomain/zero/1.0/

上述链接为通用许可文本入口；具体版权归属、NOTICE 及附加组件声明以各上游发行包携带的 LICENSE/NOTICE 为准。
