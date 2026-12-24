# HTNet grid-search configurations

Eight predefined configurations were evaluated; this was not a full Cartesian product.

| Config | Hidden | MP layers | Heads | LSTM | Dropout | LR | Loss | Parameters |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| H00_original_anchor | 128 | 2 | 1 | 2 | 0.00 | 0.001 | rmse | 728,065 |
| H01 | 64 | 2 | 2 | 1 | 0.10 | 0.001 | mae | 150,529 |
| H02 | 64 | 3 | 2 | 2 | 0.10 | 0.0007 | huber | 237,697 |
| H03 | 128 | 2 | 2 | 1 | 0.10 | 0.001 | mae | 595,969 |
| H04 | 128 | 2 | 4 | 2 | 0.10 | 0.0007 | mae | 728,065 |
| H05 | 128 | 3 | 4 | 2 | 0.15 | 0.0007 | huber | 942,337 |
| H06 | 192 | 2 | 4 | 2 | 0.15 | 0.0005 | mae | 1,632,769 |
| H07 | 256 | 2 | 4 | 2 | 0.20 | 0.0005 | huber | 2,897,921 |
