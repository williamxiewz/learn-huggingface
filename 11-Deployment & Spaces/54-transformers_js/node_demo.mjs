/**
 * Transformers.js 的 Node.js 命令行示例
 *
 * 三个任务：
 *     sentiment   情感分析（默认模型只支持英文）
 *     embed       文本向量与语义搜索（中文）
 *     zeroshot    零样本分类：不训练，直接指定候选标签（默认模型只支持英文）
 *
 * 用法示例：
 *     node node_demo.mjs --self-test          # 离线自检，不需要 npm install
 *     node node_demo.mjs                      # 默认运行 sentiment
 *     node node_demo.mjs --task embed --text "多久能收到货？"
 *     node node_demo.mjs --task zeroshot --labels "sports,politics,technology"
 *     node node_demo.mjs --model rbt3-review --models-dir ./models --text "味道不错"
 */

import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';

// @huggingface/transformers 只在需要推理时导入，因此自检不要求安装它

const DTYPES = ['fp32', 'fp16', 'q8', 'q4', 'q4f16'];

const TASKS = {
  sentiment: {
    pipeline: 'text-classification',
    model: 'Xenova/distilbert-base-uncased-finetuned-sst-2-english',
    dtype: 'q8',
    text: 'I love this product, it works perfectly!',
  },
  embed: {
    pipeline: 'feature-extraction',
    model: 'Xenova/bge-small-zh-v1.5',
    dtype: 'q8',
    text: '忘记密码怎么办？',
  },
  zeroshot: {
    pipeline: 'zero-shot-classification',
    model: 'Xenova/distilbert-base-uncased-mnli',
    dtype: 'q8',
    text: 'I was charged twice and I want my money back.',
  },
};

const DEFAULT_LABELS = 'refund,shipping,account';
const DOCUMENTS = [
  '在登录页点击“找回密码”，通过手机验证码重新设置。',
  '订单发货后，一般三到五天送达。',
  '收到商品七天内可以申请无理由退货。',
  '电子发票会在付款后发送到你的邮箱。',
];

const HELP = `用法：node node_demo.mjs [选项]

  --task <名称>        sentiment（默认）、embed 或 zeroshot
  --text <文本>        输入文本；embed 任务中表示搜索内容
  --labels <标签>      zeroshot 的候选标签，用逗号分隔（默认 ${DEFAULT_LABELS}）
  --model <模型>       Hub 模型 ID，或 --models-dir 下的目录名
  --models-dir <目录>  只从该目录加载模型，不访问网络
  --dtype <精度>       ${DTYPES.join('、')}（默认 q8）
  --self-test          离线自检，不下载模型
  --help               显示帮助`;

// ------------------------------------------------------------
// 一、纯函数：不依赖模型，可以离线测试
// ------------------------------------------------------------
function cosineSimilarity(a, b) {
  if (a.length !== b.length) {
    throw new Error(`向量维度不同：${a.length} 和 ${b.length}`);
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] ** 2;
    normB += b[i] ** 2;
  }
  if (normA === 0 || normB === 0) {
    throw new Error('零向量没有方向，无法计算余弦相似度');
  }
  return dot / Math.sqrt(normA * normB);
}

/** 按与查询向量的相似度，从高到低排列文档。 */
function rankDocuments(queryVector, documentVectors, documents) {
  return documentVectors
    .map((vector, i) => ({
      text: documents[i],
      score: cosineSimilarity(queryVector, vector),
    }))
    .sort((a, b) => b.score - a.score);
}

/** 检查一份 pipeline 配置，有问题时抛出错误。 */
function validateConfig({ pipeline, model, dtype }) {
  const supported = Object.values(TASKS).map((task) => task.pipeline);
  if (!supported.includes(pipeline)) {
    throw new Error(`不支持的 pipeline：${pipeline}`);
  }
  if (typeof model !== 'string' || !model.trim()) {
    throw new Error('模型名不能为空');
  }
  if (!DTYPES.includes(dtype)) {
    throw new Error(`不支持的 dtype：${dtype}，可选 ${DTYPES.join('、')}`);
  }
}

/** 解析命令行参数，并与任务的默认配置合并。 */
function parseCli(argv) {
  const { values } = parseArgs({
    args: argv,
    options: {
      task: { type: 'string', default: 'sentiment' },
      text: { type: 'string' },
      labels: { type: 'string', default: DEFAULT_LABELS },
      model: { type: 'string' },
      'models-dir': { type: 'string' },
      dtype: { type: 'string' },
      'self-test': { type: 'boolean', default: false },
      help: { type: 'boolean', default: false },
    },
  });

  if (!Object.hasOwn(TASKS, values.task)) {
    throw new Error(`未知任务：${values.task}，可选 ${Object.keys(TASKS).join('、')}`);
  }
  if (values['models-dir'] && !values.model) {
    throw new Error('使用 --models-dir 时，还需要用 --model 指定模型目录名');
  }

  const defaults = TASKS[values.task];
  const options = {
    ...defaults,
    task: values.task,
    text: values.text ?? defaults.text,
    model: values.model ?? defaults.model,
    dtype: values.dtype ?? defaults.dtype,
    labels: values.labels.split(',').map((label) => label.trim()).filter(Boolean),
    modelsDir: values['models-dir'],
    selfTest: values['self-test'],
    help: values.help,
  };
  validateConfig(options);
  if (!options.text.trim()) throw new Error('--text 不能为空');
  if (options.labels.length === 0) throw new Error('--labels 至少需要一个标签');
  return options;
}

// ------------------------------------------------------------
// 二、离线自检
// ------------------------------------------------------------
async function selfTest() {
  const near = (actual, expected) =>
    assert.ok(Math.abs(actual - expected) < 1e-9, `期望 ${expected}，实际 ${actual}`);

  const checks = {
    余弦相似度() {
      near(cosineSimilarity([1, 2, 3], [1, 2, 3]), 1);
      near(cosineSimilarity([1, 2, 3], [10, 20, 30]), 1); // 只看方向，与长度无关
      near(cosineSimilarity([1, 0], [0, 1]), 0);
      near(cosineSimilarity([1, 0], [-1, 0]), -1);
      assert.throws(() => cosineSimilarity([1], [1, 2]), /维度不同/);
      assert.throws(() => cosineSimilarity([0, 0], [1, 2]), /零向量/);
    },

    语义搜索排序() {
      const ranked = rankDocuments([1, 0], [[0, 1], [1, 0], [1, 1]], ['甲', '乙', '丙']);
      assert.deepEqual(ranked.map(({ text }) => text), ['乙', '丙', '甲']);
    },

    'pipeline 配置'() {
      for (const config of Object.values(TASKS)) validateConfig(config);
      const valid = TASKS.sentiment;
      assert.throws(() => validateConfig({ ...valid, pipeline: 'unknown' }), /pipeline/);
      assert.throws(() => validateConfig({ ...valid, model: '' }), /模型名/);
      assert.throws(() => validateConfig({ ...valid, dtype: 'int3' }), /dtype/);
    },

    命令行参数() {
      const defaults = parseCli([]);
      assert.equal(defaults.task, 'sentiment');
      assert.equal(defaults.dtype, 'q8');

      const custom = parseCli(['--task', 'zeroshot', '--labels', 'a, b,', '--dtype', 'fp32']);
      assert.deepEqual(custom.labels, ['a', 'b']);
      assert.equal(custom.dtype, 'fp32');

      assert.throws(() => parseCli(['--task', 'unknown']), /未知任务/);
      assert.throws(() => parseCli(['--models-dir', './models']), /--model/);
    },

    async 'package.json'() {
      const content = await readFile(new URL('./package.json', import.meta.url), 'utf8');
      const manifest = JSON.parse(content);
      assert.equal(manifest.type, 'module');
      assert.ok(manifest.dependencies['@huggingface/transformers']);
      assert.ok(!manifest.dependencies['@xenova/transformers'], '不应使用旧包名');
    },
  };

  for (const [name, check] of Object.entries(checks)) {
    await check();
    console.log(`✓ ${name}`);
  }
  console.log('自检通过。本次没有下载模型，也没有验证模型的真实输出。');
}

// ------------------------------------------------------------
// 三、真实推理
// ------------------------------------------------------------
/** 在终端中显示下载进度；输出被重定向时，只在每个文件就绪后打印一行。 */
function createProgressPrinter() {
  const { stderr } = process;
  let last = '';
  return ({ status, file, progress }) => {
    if (status === 'progress' && stderr.isTTY) {
      const line = `加载 ${file}：${Math.floor(progress)}%`;
      if (line !== last) stderr.write(`\r\x1b[K${line}`);
      last = line;
    } else if (status === 'done') {
      stderr.write(`${stderr.isTTY ? '\r\x1b[K' : ''}就绪 ${file}\n`);
    }
  };
}

async function loadPipeline({ pipeline: task, model, dtype, modelsDir }) {
  let library;
  try {
    library = await import('@huggingface/transformers');
  } catch (error) {
    if (error.code !== 'ERR_MODULE_NOT_FOUND') throw error;
    throw new Error('没有找到 @huggingface/transformers，请先在本目录运行 npm install', {
      cause: error,
    });
  }

  const { env, pipeline } = library;
  if (modelsDir) {
    env.localModelPath = path.resolve(modelsDir);
    env.allowRemoteModels = false;
  } else if (process.env.HF_ENDPOINT) {
    // Transformers.js 不会自动读取 HF_ENDPOINT，需要自己设置下载地址
    env.remoteHost = process.env.HF_ENDPOINT;
  }

  console.log(`模型：${model}（${dtype}）`);
  return pipeline(task, model, {
    device: 'cpu',
    dtype,
    progress_callback: createProgressPrinter(),
  });
}

const RUNNERS = {
  async sentiment(classifier, { text }) {
    const [{ label, score }] = await classifier(text);
    console.log(`文本：${text}`);
    console.log(`结果：${label}（${(score * 100).toFixed(1)}%）`);
  },

  async embed(extractor, { text }) {
    // BGE 模型取 [CLS] 位置的向量；换成其他模型时，请按模型卡片修改 pooling
    const tensor = await extractor([text, ...DOCUMENTS], { pooling: 'cls', normalize: true });
    const [queryVector, ...documentVectors] = tensor.tolist();
    console.log(`搜索：${text}（向量维度 ${queryVector.length}）`);
    for (const item of rankDocuments(queryVector, documentVectors, DOCUMENTS)) {
      console.log(`  ${item.score.toFixed(3)}  ${item.text}`);
    }
  },

  async zeroshot(classifier, { text, labels }) {
    // 每个标签都会填入模板，组成一个假设，再判断原文能否推出它
    const result = await classifier(text, labels, {
      hypothesis_template: 'This text is about {}.',
    });
    console.log(`文本：${text}`);
    result.labels.forEach((label, i) => {
      console.log(`  ${(result.scores[i] * 100).toFixed(1).padStart(5)}%  ${label}`);
    });
  },
};

// ------------------------------------------------------------
// 四、程序入口
// ------------------------------------------------------------
async function main() {
  const options = parseCli(process.argv.slice(2));
  if (options.help) {
    console.log(HELP);
    return;
  }
  if (options.selfTest) {
    await selfTest();
    return;
  }

  const pipe = await loadPipeline(options);
  try {
    const start = performance.now();
    await RUNNERS[options.task](pipe, options);
    console.log(`推理耗时：${(performance.now() - start).toFixed(0)} 毫秒`);
  } finally {
    await pipe.dispose(); // 释放 ONNX Runtime 占用的内存
  }
}

try {
  await main();
} catch (error) {
  console.error(`错误：${error.message}`);
  process.exitCode = 1;
}
