using System.Text.Json.Serialization;

namespace RLAgentMod
{
    public class ActionRequest
    {
        [JsonPropertyName("action_type")]
        public string ActionType { get; set; } = "";

        [JsonPropertyName("action_id")]
        public int ActionId { get; set; }

        [JsonPropertyName("card_idx")]
        public int CardIdx { get; set; }

        [JsonPropertyName("potion_idx")]
        public int PotionIdx { get; set; }

        [JsonPropertyName("target_idx")]
        public int TargetIdx { get; set; }

        [JsonPropertyName("option_idx")]
        public int OptionIdx { get; set; }
    }
}
