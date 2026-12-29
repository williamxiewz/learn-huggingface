// 推理线程：下载模型和推理都在这里完成，主线程只负责界面，因此页面不会卡住。
//
// 与 index.html 的消息约定：
//   主线程 → Worker   { type: 'run', task, device, input }
//   Worker → 主线程   { type: 'ready', webgpu, tasks }           启动完成
//                     { type: 'progress', file, loaded, total }  下载进度（字节）
//                     { type: 'running', device, dtype }         模型就绪，开始推理
//                     { type: 'token', text }                    文本生成的增量内容
//                     { type: 'result', task, data, ... }        最终结果
//                     { type: 'error', message }                 出错

// 只固定主版本，方便学习；正式上线时应写完整版本号，避免 CDN 自动更新带来变化
import {
  env,
  pipeline,
  TextStreamer,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3';

// 只从 Hugging Face Hub 下载。要加载 /models/ 目录下自己导出的模型，请改为 true
env.allowLocalModels = false;

// dtype 与 device 要搭配选择：q8 适合 WASM；WebGPU 上使用 fp32、fp16 或 q4
// prefer 是“自动”模式下的首选：小模型用 WASM 已经够快，下载量也更小
const TASKS = {
  sentiment: {
    pipeline: 'text-classification',
    model: 'Xenova/distilbert-base-uncased-finetuned-sst-2-english',
    dtype: { wasm: 'q8', webgpu: 'fp32' },
    size: { wasm: '约 70 MB', webgpu: '约 270 MB' },
    prefer: 'wasm',
  },
  embed: {
    pipeline: 'feature-extraction',
    model: 'Xenova/bge-small-zh-v1.5',
    dtype: { wasm: 'q8', webgpu: 'fp32' },
    size: { wasm: '约 25 MB', webgpu: '约 95 MB' },
    prefer: 'wasm',
  },
  generate: {
    pipeline: 'text-generation',
    model: 'onnx-community/Qwen2.5-0.5B-Instruct',
    dtype: { wasm: 'q4', webgpu: 'q4' },
    size: { wasm: '约 800 MB', webgpu: '约 800 MB' },
    prefer: 'webgpu',
  },
};

// ------------------------------------------------------------
// 一、选择设备
// ------------------------------------------------------------
async function detectWebGPU() {
  // navigator.gpu 存在，不代表一定能拿到可用的显卡，所以还要请求一次 adapter
  try {
    return Boolean(await navigator.gpu?.requestAdapter());
  } catch {
    return false;
  }
}

const webgpuReady = detectWebGPU();

async function resolveDevice(choice, config) {
  const webgpu = await webgpuReady;
  if (choice === 'webgpu' && !webgpu) {
    throw new Error('当前浏览器无法使用 WebGPU，请改用“自动”或 WASM。');
  }
  if (choice === 'auto') {
    return config.prefer === 'webgpu' && webgpu ? 'webgpu' : 'wasm';
  }
  return choice;
}

// ------------------------------------------------------------
// 二、加载并缓存 pipeline
// ------------------------------------------------------------
// 浏览器会缓存模型文件，但创建推理会话仍然很慢，所以还要在内存中保留实例
const instances = new Map(); // 任务名 → { device, promise }

function reportProgress(event) {
  // 还有 initiate、download、done、ready 等状态，这里只需要带字节数的 progress
  if (event.status !== 'progress') return;
  self.postMessage({
    type: 'progress',
    file: event.file,
    loaded: event.loaded,
    total: event.total,
  });
}

async function getPipeline(name, device) {
  const cached = instances.get(name);
  if (cached?.device === device) return cached.promise;

  // 同一个任务换了设备：先释放旧实例，避免占用两份内存
  if (cached) {
    instances.delete(name);
    await (await cached.promise).dispose();
  }

  const config = TASKS[name];
  const promise = pipeline(config.pipeline, config.model, {
    device,
    dtype: config.dtype[device],
    progress_callback: reportProgress,
  });
  instances.set(name, { device, promise });

  try {
    return await promise;
  } catch (error) {
    instances.delete(name); // 不缓存失败的结果，这样可以重试
    throw error;
  }
}

// ------------------------------------------------------------
// 三、各任务的推理逻辑
// ------------------------------------------------------------
function cosineSimilarity(a, b) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] ** 2;
    normB += b[i] ** 2;
  }
  return dot / Math.sqrt(normA * normB);
}

const RUNNERS = {
  // input：{ texts: string[] }
  async sentiment(classifier, { texts }) {
    const outputs = await classifier(texts); // 每个文本返回得分最高的一个标签
    return outputs.map(({ label, score }, i) => ({ text: texts[i], label, score }));
  },

  // input：{ query: string, documents: string[] }
  async embed(extractor, { query, documents }) {
    // BGE 模型取 [CLS] 位置的向量；换成其他模型时，请按模型卡片修改 pooling
    const tensor = await extractor([query, ...documents], {
      pooling: 'cls',
      normalize: true,
    });
    const [queryVector, ...documentVectors] = tensor.tolist();
    return documentVectors
      .map((vector, i) => ({
        text: documents[i],
        score: cosineSimilarity(queryVector, vector),
      }))
      .sort((a, b) => b.score - a.score);
  },

  // input：{ prompt: string }
  async generate(generator, { prompt }) {
    let tokens = 0;
    const streamer = new TextStreamer(generator.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (text) => self.postMessage({ type: 'token', text }),
      token_callback_function: (ids) => {
        tokens += ids.length;
      },
    });
    // 传入消息列表时，pipeline 会自动套用模型的对话模板
    const messages = [
      { role: 'system', content: '你是一个简洁、友好的中文助手。' },
      { role: 'user', content: prompt },
    ];
    const outputs = await generator(messages, {
      max_new_tokens: 256,
      do_sample: false,
      streamer,
    });
    return { text: outputs[0].generated_text.at(-1).content, tokens };
  },
};

// ------------------------------------------------------------
// 四、处理消息
// ------------------------------------------------------------
self.addEventListener('message', async ({ data }) => {
  if (data.type !== 'run') return;

  try {
    const config = TASKS[data.task];
    if (!config) throw new Error(`未知任务：${data.task}`);
    const device = await resolveDevice(data.device, config);

    const loadStart = performance.now();
    const pipe = await getPipeline(data.task, device);
    const loadMs = performance.now() - loadStart;

    const dtype = config.dtype[device];
    self.postMessage({ type: 'running', device, dtype });

    const inferStart = performance.now();
    const result = await RUNNERS[data.task](pipe, data.input);
    const inferMs = performance.now() - inferStart;

    self.postMessage({
      type: 'result',
      task: data.task,
      data: result,
      device,
      dtype,
      loadMs,
      inferMs,
    });
  } catch (error) {
    console.error(error);
    self.postMessage({ type: 'error', message: String(error?.message ?? error) });
  }
});

// 模型配置只在本文件中维护，启动后发给页面展示
webgpuReady.then((webgpu) => {
  self.postMessage({ type: 'ready', webgpu, tasks: TASKS });
});
