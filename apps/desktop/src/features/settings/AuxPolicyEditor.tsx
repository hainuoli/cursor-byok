import { useMemo } from "react";
import { pluginText, type AuxPolicyKind, type AuxSelection } from "../../shared/api";
import { useI18n } from "../../i18n/store";
import { useAppStore } from "../../shared/store/appStore";
import { ModelSelect, type ModelSelectOption } from "../../shared/ui/ModelSelect";
import { Select } from "../../shared/ui/Select";
import { claudeIcon, flatColorOrganizationIcon, openAiIcon } from "../../shared/ui/icons";
import { modelProviderName } from "../../shared/utils/modelProvider";
import styles from "./AuxSettingsCard.module.scss";

const INHERIT = "__inherit__";

export function policyKindLabel(kind: AuxPolicyKind) {
  if (kind === "none") return t("不执行");
  if (kind === "current") return t("跟随当前对话模型");
  if (kind === "byok") return t("指定 BYOK 模型");
  return t("指定官方模型");
}

export function selectionSummary(
  value: AuxSelection | null,
  _unified: AuxSelection,
  modelLabel: (id: string) => string,
) {
  if (value === null) return t("跟随统一策略");
  const base = policyKindLabel(value.kind);
  if (value.kind === "byok" || value.kind === "cursor") {
    const model = value.model_id.trim();
    return model ? `${base} · ${modelLabel(model)}` : base;
  }
  return base;
}

export function normalizeAuxSelection(selection: AuxSelection): AuxSelection {
  const kind = selection.kind;
  if (kind === "none" || kind === "current") {
    return { kind, model_id: "" };
  }
  return { kind, model_id: selection.model_id.trim() };
}

export function validateAuxDraft(
  settings: {
    unified: AuxSelection;
    summarization: AuxSelection | null;
    thinking_notes: AuxSelection | null;
    prompt_cache_refill: AuxSelection | null;
    prompt_suggestion: AuxSelection | null;
  },
  supportsCursor: boolean,
): string | null {
  const check = (label: string, value: AuxSelection | null, required = false) => {
    const selection = value ?? settings.unified;
    if (!required && value === null) return null;
    if (selection.kind === "byok" && !selection.model_id.trim()) {
      return t("{label} 需要选择 BYOK 模型", { label });
    }
    if (selection.kind === "cursor") {
      if (!supportsCursor) return t("{label} 的「指定官方模型」需要登录官方 Cursor 账号", { label });
      if (!selection.model_id.trim()) return t("{label} 需要选择官方模型", { label });
    }
    return null;
  };
  return (
    check(t("统一策略"), settings.unified, true)
    ?? check(t("上下文压缩摘要"), settings.summarization)
    ?? check(t("思考笔记"), settings.thinking_notes)
    ?? check(t("提示词缓存保活"), settings.prompt_cache_refill)
    ?? check(t("追问建议"), settings.prompt_suggestion)
  );
}

export function AuxPolicyEditor({
  value,
  unified,
  allowInherit,
  hideNoneOption,
  officialModels,
  supportsCursor,
  disabled,
  onChange,
}: {
  value: AuxSelection | null;
  unified: AuxSelection;
  allowInherit?: boolean;
  /** Summarization cannot be disabled; hide the "none" policy kind. */
  hideNoneOption?: boolean;
  officialModels: string[];
  supportsCursor: boolean;
  disabled?: boolean;
  onChange: (value: AuxSelection | null) => void;
}) {
  const { models, plugins } = useAppStore();
  const { locale } = useI18n();

  const modelOptions = useMemo(() => {
    const options: ModelSelectOption[] = [];
    const seen = new Set<string>();
    for (const model of models) {
      seen.add(model.model_hash);
      options.push({
        value: model.model_hash,
        label: model.display_name && model.display_name !== model.model_id
          ? `${model.display_name}（${model.model_id}）`
          : model.display_name || model.model_id,
        group: modelProviderName(model),
        icon: model.type === "anthropic" ? claudeIcon : openAiIcon,
      });
    }
    for (const plugin of plugins) {
      for (const provider of plugin.providers) {
        if (!provider.configured) continue;
        const group = pluginText(provider.displayName, locale) || plugin.name;
        for (const model of provider.models.filter((model) => model.enabled)) {
          seen.add(model.id);
          options.push({
            value: model.id,
            label: model.displayName,
            group,
            iconSrc: model.icon || undefined,
            icon: model.icon ? undefined : flatColorOrganizationIcon,
          });
        }
      }
    }
    const effective = value ?? unified;
    if (effective.kind === "byok" && effective.model_id && !seen.has(effective.model_id)) {
      options.push({ value: effective.model_id, label: effective.model_id, group: "Cursor" });
    }
    return options;
  }, [locale, models, plugins, unified, value]);

  const effective = value ?? unified;
  const policyKind = hideNoneOption && effective.kind === "none" ? "current" : effective.kind;
  const modeValue = allowInherit && value === null ? INHERIT : policyKind;

  const inheritUnifiedNone = hideNoneOption && allowInherit && value === null && unified.kind === "none";
  const kindOptions = [
    ...(allowInherit ? [{ value: INHERIT, label: t("跟随统一策略") }] : []),
    ...(!hideNoneOption ? [{ value: "none", label: t("不执行") }] : []),
    { value: "current", label: t("跟随当前对话模型") },
    { value: "byok", label: t("指定 BYOK 模型") },
    ...(supportsCursor ? [{ value: "cursor", label: t("指定官方模型") }] : []),
  ];

  const cursorOptions = officialModels.map((slug) => ({ value: slug, label: slug }));

  const setKind = (raw: string) => {
    if (allowInherit && raw === INHERIT) {
      onChange(null);
      return;
    }
    const kind = raw as AuxPolicyKind;
    onChange(normalizeAuxSelection({ kind, model_id: kind === "byok" || kind === "cursor" ? effective.model_id : "" }));
  };

  return (
    <div className={styles.editor}>
      <div className={styles.control}>
        <Select
          value={modeValue}
          ariaLabel={t("辅助推理策略")}
          disabled={disabled}
          options={kindOptions}
          onChange={setKind}
        />
        {!supportsCursor && <small className={styles.hint}>{t("「指定官方模型」需要登录官方 Cursor 账号，当前不可用。")}</small>}
        {inheritUnifiedNone && (
          <small className={styles.hint}>
            {t("压缩上下文不支持禁用；跟随统一策略且全局为「不执行」时，将自动使用「跟随当前对话模型」。")}
          </small>
        )}
      </div>
      {policyKind === "byok" && modeValue !== INHERIT && (
        <div className={styles.modelControl}>
          <ModelSelect
            mode="single"
            value={effective.model_id}
            options={modelOptions}
            disabled={disabled}
            label={t("BYOK 模型")}
            onChange={(modelId) => onChange(normalizeAuxSelection({ kind: "byok", model_id: modelId }))}
          />
        </div>
      )}
      {policyKind === "cursor" && modeValue !== INHERIT && (
        <div className={styles.control}>
          <Select
            value={effective.model_id}
            ariaLabel={t("官方模型")}
            disabled={disabled || !supportsCursor || cursorOptions.length === 0}
            options={cursorOptions.length
              ? cursorOptions
              : [{ value: "", label: t("暂无可用官方模型") }]}
            onChange={(modelId) => onChange(normalizeAuxSelection({ kind: "cursor", model_id: modelId }))}
          />
          {!supportsCursor && <small className={styles.hint}>{t("需要登录官方 Cursor 账号后才能使用官方模型。")}</small>}
        </div>
      )}
    </div>
  );
}