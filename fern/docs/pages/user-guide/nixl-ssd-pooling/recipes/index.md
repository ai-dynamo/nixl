---
title: Recipes
description: Complete, runnable combinations of NIXL SSD Pooling settings.
---

A recipe is a complete, runnable combination of settings for one way of using NIXL SSD Pooling: a
config with every choice commented, an example script in `examples/recipes/`, and a page that
says what it sets, why, and what it costs.

| Recipe | Use it when | Discovery | Key lookup | Reclaimer |
|---|---|---|---|---|
| [blackbox](/nixl/user-guide/nixl-ssd-pooling/recipes/blackbox) | The application only stores and loads keys, as SGLang HiCache does | etcd | etcd | LRU |
| [indexed](/nixl/user-guide/nixl-ssd-pooling/recipes/indexed) | The application keeps its own key index and decides placement and deletes | etcd | none | off |
| [kvcr](/nixl/user-guide/nixl-ssd-pooling/recipes/kvcr) | The application embeds an Agent as an SSD tier and connects peers and tracks keys itself ([KVCR](https://github.com/ai-dynamo/kvcr)) | none (`add_peer`) | none (hints) | off |
